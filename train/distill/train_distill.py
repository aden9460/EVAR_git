"""
蒸馏训练主脚本

基于原始train.py修改，添加蒸馏支持。
保持所有原有功能：DDP、progressive training、数据加载等。
"""

import gc
import os
import shutil
import sys
import time
import warnings
from pathlib import Path
from functools import partial

# 首先设置路径，确保能找到上级目录的模块
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader


import dist
from utils import arg_util, misc
from utils.data import build_dataset
from utils.data_sampler import DistInfiniteBatchSampler, EvalDistributedSampler
from utils.misc import auto_resume

# 导入蒸馏相关模块
from distillation_trainer import DistillationVARTrainer
import distill_utils


def build_everything_distill(args: arg_util.Args):
    """扩展build_everything函数，添加蒸馏支持

    基于原train.py的build_everything函数，添加教师模型加载和蒸馏训练器构建。
    """
    # ========== 原有构建逻辑（完全保持不变） ==========

    # resume
    auto_resume_info, start_ep, start_it, trainer_state, args_state = auto_resume(args, 'ar-ckpt-best*.pth')

    # 将args实例传递给basic_var模块
    from models import basic_var
    basic_var.args = args

    # create tensorboard logger
    tb_lg: misc.TensorboardLogger
    with_tb_lg = dist.is_master()
    if with_tb_lg:
        os.makedirs(args.tb_log_dir_path, exist_ok=True)
        # noinspection PyTypeChecker
        # tb_lg = misc.DistLogger(misc.TensorboardLogger(log_dir=args.tb_log_dir_path, filename_suffix=f'__{misc.time_str(\"%m%d_%H%M\")}'), verbose=True)
        tb_lg = misc.DistLogger(misc.TensorboardLogger(log_dir=args.tb_log_dir_path, filename_suffix=f'__{misc.time_str("%m%d_%H%M")}'), verbose=True)
        tb_lg.flush()
    else:
        # noinspection PyTypeChecker
        tb_lg = misc.DistLogger(None, verbose=False)
    dist.barrier()

    # log args
    print(f'global bs={args.glb_batch_size}, local bs={args.batch_size}')
    print(f'initial args:\\n{str(args)}')

    # build data
    if not args.local_debug:
        print(f'[build PT data] ...\\n')
        num_classes, dataset_train, dataset_val = build_dataset(
            args.data_path, final_reso=args.data_load_reso, hflip=args.hflip, mid_reso=args.mid_reso,
        )
        types = str((type(dataset_train).__name__, type(dataset_val).__name__))

        ld_val = DataLoader(
            dataset_val, num_workers=0, pin_memory=True,
            batch_size=round(args.batch_size*1.5), sampler=EvalDistributedSampler(dataset_val, num_replicas=dist.get_world_size(), rank=dist.get_rank()),
            shuffle=False, drop_last=False,
        )
        del dataset_val

        ld_train = DataLoader(
            dataset=dataset_train, num_workers=args.workers, pin_memory=True,
            generator=args.get_different_generator_for_each_rank(), # worker_init_fn=worker_init_fn,
            batch_sampler=DistInfiniteBatchSampler(
                dataset_len=len(dataset_train), glb_batch_size=args.glb_batch_size, same_seed_for_all_ranks=args.same_seed_for_all_ranks,
                shuffle=True, fill_last=True, rank=dist.get_rank(), world_size=dist.get_world_size(), start_ep=start_ep, start_it=start_it,
            ),
        )
        del dataset_train

        [print(line) for line in auto_resume_info]
        print(f'[dataloader multi processing] ...', end='', flush=True)
        stt = time.time()
        iters_train = len(ld_train)
        ld_train = iter(ld_train)
        # noinspection PyArgumentList
        print(f'     [dataloader multi processing](*) finished! ({time.time()-stt:.2f}s)', flush=True, clean=True)
        print(f'[dataloader] gbs={args.glb_batch_size}, lbs={args.batch_size}, iters_train={iters_train}, types(tr, va)={types}')

    else:
        num_classes = 1000
        ld_val = ld_train = None
        iters_train = 10

    # build models
    from torch.nn.parallel import DistributedDataParallel as DDP
    from models import VAR, VQVAE, build_vae_var
    from trainer import VARTrainer
    from utils.amp_sc import AmpOptimizer
    from utils.lr_control import filter_params

    vae_local, var_wo_ddp = build_vae_var(
        V=4096, Cvae=32, ch=160, share_quant_resi=4,        # hard-coded VQVAE hyperparameters
        device=dist.get_device(), patch_nums=args.patch_nums,
        num_classes=num_classes, depth=args.depth, shared_aln=args.saln, attn_l2_norm=args.anorm,
        flash_if_available=args.fuse, fused_if_available=args.fuse,
        init_adaln=args.aln, init_adaln_gamma=args.alng, init_head=args.hd, init_std=args.ini, args=args
    )

    # 加载学生模型初始权重（仅在非resume时）
    if trainer_state is None or len(trainer_state) == 0:
        # 首次训练：从指定路径加载初始剪枝权重
        print(f"[学生模型] 首次训练，加载初始权重: {args.var_path}")
        checkpoint = torch.load(args.var_path, map_location='cpu')
        if 'trainer' in checkpoint:
            print("[学生模型] 检测到训练checkpoint格式，提取模型权重...")
            if 'var_wo_ddp' in checkpoint['trainer']:
                model_weights = checkpoint['trainer']['var_wo_ddp']
                var_wo_ddp.load_state_dict(model_weights, strict=True)
                print("[学生模型] 成功加载初始权重")
            else:
                print("[学生模型] 警告：checkpoint中未找到var_wo_ddp，尝试直接加载...")
                var_wo_ddp.load_state_dict(checkpoint, strict=True)
        else:
            print("[学生模型] 加载原始模型权重...")
            var_wo_ddp.load_state_dict(checkpoint, strict=True)
    else:
        # 断点续训：跳过初始权重加载，稍后由trainer.load_state_dict恢复
        print(f"[学生模型] 检测到resume checkpoint (epoch {start_ep})，跳过初始权重加载")
        print(f"[学生模型] 模型权重将通过 trainer.load_state_dict 恢复")

    vae_ckpt = args.vae_path
    vae_local.load_state_dict(torch.load(vae_ckpt, map_location='cpu'), strict=False)
    if dist.is_local_master():
        if not os.path.exists(vae_ckpt):
            os.system(f'wget https://huggingface.co/FoundationVision/var/resolve/main/{vae_ckpt}')
    dist.barrier()

    vae_local: VQVAE = args.compile_model(vae_local, args.vfast)
    var_wo_ddp: VAR = args.compile_model(var_wo_ddp, args.tfast)
    var: DDP = (DDP if dist.initialized() else NullDDP)(var_wo_ddp, device_ids=[dist.get_local_rank()], find_unused_parameters=False, broadcast_buffers=False)

    print(f'[INIT] VAR model = {var_wo_ddp}\\n\\n')
    count_p = lambda m: f'{sum(p.numel() for p in m.parameters())/1e6:.2f}'
    print(f'[INIT][#para] ' + ', '.join([f'{k}={count_p(m)}' for k, m in (('VAE', vae_local), ('VAE.enc', vae_local.encoder), ('VAE.dec', vae_local.decoder), ('VAE.quant', vae_local.quantize))]))
    print(f'[INIT][#para] ' + ', '.join([f'{k}={count_p(m)}' for k, m in (('VAR', var_wo_ddp),)]) + '\\n\\n')

    # ========== 蒸馏特定：加载教师模型 ==========
    teacher_model = None
    if args.enable_distillation and args.teacher_model_path:
        print(f"\\n{'='*60}")
        print("开始加载教师模型...")
        try:
            teacher_model = distill_utils.load_teacher_model(args)
            print("教师模型加载成功")

            # 打印蒸馏配置摘要
            if dist.is_master():
                config_summary = distill_utils.create_distill_config_summary(args)
                print(config_summary)

        except Exception as e:
            print(f"教师模型加载失败: {e}")
            print("将使用普通训练模式")
            args.enable_distillation = False
            teacher_model = None
        print(f"{'='*60}\\n")

    # build optimizer
    names, paras, para_groups = filter_params(var_wo_ddp, nowd_keys={
        'cls_token', 'start_token', 'task_token', 'cfg_uncond',
        'pos_embed', 'pos_1LC', 'pos_start', 'start_pos', 'lvl_embed',
        'gamma', 'beta',
        'ada_gss', 'moe_bias',
        'scale_mul',
    })
    opt_clz = {
        'adam':  partial(torch.optim.AdamW, betas=(0.9, 0.95), fused=args.afuse),
        'adamw': partial(torch.optim.AdamW, betas=(0.9, 0.95), fused=args.afuse),
    }[args.opt.lower().strip()]
    opt_kw = dict(lr=args.tlr, weight_decay=0)
    print(f'[INIT] optim={opt_clz}, opt_kw={opt_kw}\\n')

    var_optim = AmpOptimizer(
        mixed_precision=args.fp16, optimizer=opt_clz(params=para_groups, **opt_kw), names=names, paras=paras,
        grad_clip=args.tclip, n_gradient_accumulation=args.ac
    )
    del names, paras, para_groups

    # ========== 选择训练器：蒸馏训练器或普通训练器 ==========
    if teacher_model is not None:
        trainer = DistillationVARTrainer(
            args=args,
            teacher_model=teacher_model,
            device=args.device, patch_nums=args.patch_nums, resos=args.resos,
            vae_local=vae_local, var_wo_ddp=var_wo_ddp, var=var,
            var_opt=var_optim, label_smooth=args.ls,
        )
        print(f"[训练器] 使用蒸馏训练器 (DistillationVARTrainer)")
        print(f"[蒸馏模式] {args.distill_type} 蒸馏，权重 {args.distill_alpha}/{args.distill_beta}")
    else:
        trainer = VARTrainer(
            device=args.device, patch_nums=args.patch_nums, resos=args.resos,
            vae_local=vae_local, var_wo_ddp=var_wo_ddp, var=var,
            var_opt=var_optim, label_smooth=args.ls,
        )
        print(f"[训练器] 使用普通训练器 (VARTrainer)")

    if trainer_state is not None and len(trainer_state):
        print(f"[Resume] 恢复训练器状态 (epoch {start_ep}, iter {start_it})...")
        trainer.load_state_dict(trainer_state, strict=False, skip_vae=True)  # don't load vae again
        print(f"[Resume] 成功恢复，将从 epoch {start_ep} 继续训练")
    else:
        print(f"[训练器] 使用初始状态，从 epoch 0 开始")
    del vae_local, var_wo_ddp, var, var_optim

    if args.local_debug:
        rng = torch.Generator('cpu')
        rng.manual_seed(0)
        B = 4
        inp = torch.rand(B, 3, args.data_load_reso, args.data_load_reso)
        label = torch.ones(B, dtype=torch.long)

        me = misc.MetricLogger(delimiter='  ')
        trainer.train_step(
            it=0, g_it=0, stepping=True, metric_lg=me, tb_lg=tb_lg,
            inp_B3HW=inp, label_B=label, prog_si=args.pg0, prog_wp_it=20,
        )
        trainer.load_state_dict(trainer.state_dict())
        trainer.train_step(
            it=99, g_it=599, stepping=True, metric_lg=me, tb_lg=tb_lg,
            inp_B3HW=inp, label_B=label, prog_si=-1, prog_wp_it=20,
        )
        print({k: meter.global_avg for k, meter in me.meters.items()})

        args.dump_log(); tb_lg.flush(); tb_lg.close()
        if isinstance(sys.stdout, misc.SyncPrint) and isinstance(sys.stderr, misc.SyncPrint):
            sys.stdout.close(), sys.stderr.close()
        exit(0)

    dist.barrier()
    return (
        tb_lg, trainer, start_ep, start_it,
        iters_train, ld_train, ld_val
    )


def main_distillation_training():
    """主蒸馏训练函数

    基于原train.py的main_training函数，添加蒸馏参数验证。
    """
    args: arg_util.Args = arg_util.init_dist_and_get_args()

    # 蒸馏参数验证
    if args.enable_distillation:
        try:
            args.validate_distill_args()
            print("[参数验证] 蒸馏参数验证通过")
        except Exception as e:
            print(f"[参数验证] 蒸馏参数验证失败: {e}")
            print("[参数验证] 将禁用蒸馏，使用普通训练")
            args.enable_distillation = False

    if args.local_debug:
        torch.autograd.set_detect_anomaly(True)

    (
        tb_lg, trainer,
        start_ep, start_it,
        iters_train, ld_train, ld_val
    ) = build_everything_distill(args)

    # ========== 训练循环（完全保持原有逻辑） ==========
    start_time = time.time()
    best_L_mean, best_L_tail, best_acc_mean, best_acc_tail = 999., 999., -1., -1.
    best_val_loss_mean, best_val_loss_tail, best_val_acc_mean, best_val_acc_tail = 999, 999, -1, -1

    L_mean, L_tail = -1, -1
    for ep in range(start_ep, args.ep):
        if hasattr(ld_train, 'sampler') and hasattr(ld_train.sampler, 'set_epoch'):
            ld_train.sampler.set_epoch(ep)
            if ep < 3:
                # noinspection PyArgumentList
                print(f'[{type(ld_train).__name__}] [ld_train.sampler.set_epoch({ep})]', flush=True, force=True)
        tb_lg.set_step(ep * iters_train)

        stats, (sec, remain_time, finish_time) = train_one_ep(
            ep, ep == start_ep, start_it if ep == start_ep else 0, args, tb_lg, ld_train, iters_train, trainer
        )

        L_mean, L_tail, acc_mean, acc_tail, grad_norm = stats['Lm'], stats['Lt'], stats['Accm'], stats['Acct'], stats['tnm']
        best_L_mean, best_acc_mean = min(best_L_mean, L_mean), max(best_acc_mean, acc_mean)
        if L_tail != -1: best_L_tail, best_acc_tail = min(best_L_tail, L_tail), max(best_acc_tail, acc_tail)
        args.L_mean, args.L_tail, args.acc_mean, args.acc_tail, args.grad_norm = L_mean, L_tail, acc_mean, acc_tail, grad_norm
        args.cur_ep = f'{ep+1}/{args.ep}'
        args.remain_time, args.finish_time = remain_time, finish_time

        AR_ep_loss = dict(L_mean=L_mean, L_tail=L_tail, acc_mean=acc_mean, acc_tail=acc_tail)

        # 添加蒸馏损失记录
        if hasattr(trainer, 'get_distill_stats'):
            distill_stats = trainer.get_distill_stats()
            if distill_stats['total_steps'] > 0:
                AR_ep_loss.update({
                    'distill_task_loss': distill_stats['avg_task_loss'],
                    'distill_distill_loss': distill_stats['avg_distill_loss'],
                    'distill_similarity': distill_stats['avg_logits_similarity']
                })

        is_val_and_also_saving = (ep + 1) % args.ckpt_save_interval == 0 or (ep + 1) == args.ep
        if is_val_and_also_saving:
            # 清理显存碎片，为验证准备
            torch.cuda.empty_cache()

            val_loss_mean, val_loss_tail, val_acc_mean, val_acc_tail, tot, cost = trainer.eval_ep(ld_val)
            best_updated = best_val_loss_tail > val_loss_tail
            best_val_loss_mean, best_val_loss_tail = min(best_val_loss_mean, val_loss_mean), min(best_val_loss_tail, val_loss_tail)
            best_val_acc_mean, best_val_acc_tail = max(best_val_acc_mean, val_acc_mean), max(best_val_acc_tail, val_acc_tail)
            AR_ep_loss.update(vL_mean=val_loss_mean, vL_tail=val_loss_tail, vacc_mean=val_acc_mean, vacc_tail=val_acc_tail)
            args.vL_mean, args.vL_tail, args.vacc_mean, args.vacc_tail = val_loss_mean, val_loss_tail, val_acc_mean, val_acc_tail
            print(f' [*] [ep{ep}]  (val {tot})  Lm: {L_mean:.4f}, Lt: {L_tail:.4f}, Acc m&t: {acc_mean:.2f} {acc_tail:.2f},  Val cost: {cost:.2f}s')

            if dist.is_local_master():
                # 创建带epoch编号的checkpoint文件名
                local_out_ckpt_ep = os.path.join(args.local_out_dir_path, f'ar-ckpt-ep{ep+1:03d}.pth')
                local_out_ckpt_last = os.path.join(args.local_out_dir_path, 'ar-ckpt-last.pth')
                local_out_ckpt_best = os.path.join(args.local_out_dir_path, 'ar-ckpt-best.pth')

                print(f'[saving ckpt] ep{ep+1} ...', end='', flush=True)

                # 保存主文件（带epoch编号）
                torch.save({
                    'epoch':    ep+1,
                    'iter':     0,
                    'trainer':  trainer.state_dict(),
                    'args':     args.state_dict(),
                }, local_out_ckpt_ep)

                # 同时保存为 last.pth（用于断点续训）
                shutil.copy(local_out_ckpt_ep, local_out_ckpt_last)

                # 如果是最佳模型，也保存为 best.pth
                if best_updated:
                    shutil.copy(local_out_ckpt_ep, local_out_ckpt_best)
                    print(f'     [saving ckpt](*) finished!  @ {local_out_ckpt_ep} (best)', flush=True, clean=True)
                else:
                    print(f'     [saving ckpt](*) finished!  @ {local_out_ckpt_ep}', flush=True, clean=True)
            dist.barrier()

        print(    f'     [ep{ep}]  (training )  Lm: {best_L_mean:.3f} ({L_mean:.3f}), Lt: {best_L_tail:.3f} ({L_tail:.3f}),  Acc m&t: {best_acc_mean:.2f} {best_acc_tail:.2f},  Remain: {remain_time},  Finish: {finish_time}', flush=True)
        tb_lg.update(head='AR_ep_loss', step=ep+1, **AR_ep_loss)
        tb_lg.update(head='AR_z_burnout', step=ep+1, rest_hours=round(sec / 60 / 60, 2))
        args.dump_log(); tb_lg.flush()

    total_time = f'{(time.time() - start_time) / 60 / 60:.1f}h'
    print('\\n\\n')
    print(f'  [*] [蒸馏训练完成]  总耗时: {total_time},   Lm: {best_L_mean:.3f} ({L_mean}),   Lt: {best_L_tail:.3f} ({L_tail})')

    # 打印蒸馏训练总结
    if hasattr(trainer, 'get_distill_stats'):
        distill_stats = trainer.get_distill_stats()
        if distill_stats['total_steps'] > 0:
            total_steps = distill_stats["total_steps"]
            avg_task_loss = distill_stats["avg_task_loss"]
            avg_distill_loss = distill_stats["avg_distill_loss"]
            avg_similarity = distill_stats["avg_logits_similarity"]

            print(f'  [*] [蒸馏统计]  总步数: {total_steps}')
            print(f'                   平均任务损失: {avg_task_loss:.4f}')
            print(f'                   平均蒸馏损失: {avg_distill_loss:.4f}')
            print(f'                   平均相似度: {avg_similarity:.4f}')

    print('\\n\\n')

    del stats
    del iters_train, ld_train
    time.sleep(3), gc.collect(), torch.cuda.empty_cache(), time.sleep(3)

    args.remain_time, args.finish_time = '-', time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() - 60))
    print(f'final args:\n\n{str(args)}')
    args.dump_log(); tb_lg.flush(); tb_lg.close()
    dist.barrier()


def train_one_ep(ep: int, is_first_ep: bool, start_it: int, args: arg_util.Args, tb_lg: misc.TensorboardLogger, ld_or_itrt, iters_train: int, trainer):
    """训练一个epoch（完全保持原有逻辑）

    从原train.py复制，无需修改。
    """
    # import heavy packages after Dataloader object creation
    from trainer import VARTrainer
    from utils.lr_control import lr_wd_annealing

    step_cnt = 0
    me = misc.MetricLogger(delimiter='  ')
    me.add_meter('tlr', misc.SmoothedValue(window_size=1, fmt='{value:.2g}'))
    me.add_meter('tnm', misc.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    [me.add_meter(x, misc.SmoothedValue(fmt='{median:.3f} ({global_avg:.3f})')) for x in ['Lm', 'Lt']]
    [me.add_meter(x, misc.SmoothedValue(fmt='{median:.2f} ({global_avg:.2f})')) for x in ['Accm', 'Acct']]

    # 添加蒸馏相关指标
    if hasattr(trainer, 'distill_losses'):
        [me.add_meter(x, misc.SmoothedValue(fmt='{median:.4f} ({global_avg:.4f})')) for x in ['TaskL', 'DistillL', 'TotalL']]

    header = f'[Ep]: [{ep:4d}/{args.ep}]'

    if is_first_ep:
        warnings.filterwarnings('ignore', category=DeprecationWarning)
        warnings.filterwarnings('ignore', category=UserWarning)
    g_it, max_it = ep * iters_train, args.ep * iters_train

    for it, (inp, label) in me.log_every(start_it, iters_train, ld_or_itrt, 30 if iters_train > 8000 else 5, header):
        g_it = ep * iters_train + it
        if it < start_it: continue
        if is_first_ep and it == start_it: warnings.resetwarnings()

        inp = inp.to(args.device, non_blocking=True)
        label = label.to(args.device, non_blocking=True)

        args.cur_it = f'{it+1}/{iters_train}'

        wp_it = args.wp * iters_train
        min_tlr, max_tlr, min_twd, max_twd = lr_wd_annealing(args.sche, trainer.var_opt.optimizer, args.tlr, args.twd, args.twde, g_it, wp_it, max_it, wp0=args.wp0, wpe=args.wpe)
        args.cur_lr, args.cur_wd = max_tlr, max_twd

        if args.pg: # default: args.pg == 0.0, means no progressive training, won't get into this
            if g_it <= wp_it: prog_si = args.pg0
            elif g_it >= max_it*args.pg: prog_si = len(args.patch_nums) - 1
            else:
                delta = len(args.patch_nums) - 1 - args.pg0
                progress = min(max((g_it - wp_it) / (max_it*args.pg - wp_it), 0), 1) # from 0 to 1
                prog_si = args.pg0 + round(progress * delta)    # from args.pg0 to len(args.patch_nums)-1
        else:
            prog_si = -1

        stepping = (g_it + 1) % args.ac == 0
        step_cnt += int(stepping)

        grad_norm, scale_log2 = trainer.train_step(
            it=it, g_it=g_it, stepping=stepping, metric_lg=me, tb_lg=tb_lg,
            inp_B3HW=inp, label_B=label, prog_si=prog_si, prog_wp_it=args.pgwp * iters_train,
        )

        me.update(tlr=max_tlr)
        tb_lg.set_step(step=g_it)
        tb_lg.update(head='AR_opt_lr/lr_min', sche_tlr=min_tlr)
        tb_lg.update(head='AR_opt_lr/lr_max', sche_tlr=max_tlr)
        tb_lg.update(head='AR_opt_wd/wd_max', sche_twd=max_twd)
        tb_lg.update(head='AR_opt_wd/wd_min', sche_twd=min_twd)
        tb_lg.update(head='AR_opt_grad/fp16', scale_log2=scale_log2)

        if args.tclip > 0:
            tb_lg.update(head='AR_opt_grad/grad', grad_norm=grad_norm)
            tb_lg.update(head='AR_opt_grad/grad', grad_clip=args.tclip)

    me.synchronize_between_processes()
    return {k: meter.global_avg for k, meter in me.meters.items()}, me.iter_time.time_preds(max_it - (g_it + 1) + (args.ep - ep) * 15)  # +15: other cost


class NullDDP(torch.nn.Module):
    """空DDP包装器（从原train.py复制）"""
    def __init__(self, module, *args, **kwargs):
        super(NullDDP, self).__init__()
        self.module = module
        self.require_backward_grad_sync = False

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


if __name__ == '__main__':
    try:
        main_distillation_training()
    finally:
        dist.finalize()
        if isinstance(sys.stdout, misc.SyncPrint) and isinstance(sys.stderr, misc.SyncPrint):
            sys.stdout.close(), sys.stderr.close()