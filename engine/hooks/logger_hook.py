from .base_hook import BaseHook
from .registry import HOOKS

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None


@HOOKS.register_module
class TextLoggerHook(BaseHook):
    def after_iter(self, runner):
        if self.every_n_iters(runner, runner.cfg.log_config['interval']):
            log_str = (f"Epoch [{runner.epoch + 1}][{runner.inner_iter + 1}/{runner.max_iters_per_epoch}]  "
                       f"lr: {runner.current_lr:.5f},  loss: {runner.outputs['loss']:.4f}")
            print(log_str)

    def every_n_iters(self, runner, n):
        return (runner.inner_iter + 1) % n == 0 if n > 0 else False


@HOOKS.register_module
class TensorboardLoggerHook(BaseHook):
    def __init__(self):
        if SummaryWriter is None:
            raise ImportError('Please install tensorboard: pip install tensorboard')
        self.writer = None

    def before_run(self, runner):
        log_dir = runner.work_dir / 'tf_logs'
        self.writer = SummaryWriter(str(log_dir))
        print(f"TensorBoard log will be saved to: {log_dir}")

    def after_iter(self, runner):
        if self.every_n_iters(runner, runner.cfg.log_config['interval']):
            self.writer.add_scalar('train/loss', runner.outputs['loss'], runner.global_iter)
            self.writer.add_scalar('train/lr', runner.current_lr, runner.global_iter)

    def after_epoch(self, runner):
        if 'val_metrics' in runner.outputs:
            for metric, value in runner.outputs['val_metrics'].items():
                self.writer.add_scalar(f'val/{metric}', value, runner.epoch + 1)

    def after_run(self, runner):
        if self.writer:
            self.writer.close()

    def every_n_iters(self, runner, n):
        return (runner.inner_iter + 1) % n == 0 if n > 0 else False


@HOOKS.register_module
class TensorboardLoggerHook(BaseHook):
    def __init__(self):
        if SummaryWriter is None:
            raise ImportError('Please install tensorboardX to use TensorboardLoggerHook.')
        self.writer = None

    def before_run(self, runner):
        log_dir = runner.work_dir / 'tf_logs'
        self.writer = SummaryWriter(str(log_dir))
        print(f"Tensorboard log will be saved to: {log_dir}")

    def after_iter(self, runner):
        if self.every_n_iters(runner, runner.cfg.log_config['interval']):
            self.writer.add_scalar('train/loss', runner.outputs['loss'], runner.global_iter)
            self.writer.add_scalar('train/lr', runner.current_lr, runner.global_iter)

    def after_epoch(self, runner):
        if 'val_metrics' in runner.outputs:
            for metric, value in runner.outputs['val_metrics'].items():
                self.writer.add_scalar(f'val/{metric}', value, runner.epoch + 1)

    def after_run(self, runner):
        if self.writer:
            self.writer.close()

    def every_n_iters(self, runner, n):
        return (runner.inner_iter + 1) % n == 0 if n > 0 else False
