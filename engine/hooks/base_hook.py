class BaseHook:
    def before_run(self, runner):
        pass

    def after_run(self, runner):
        pass

    def before_epoch(self, runner):
        pass

    def after_epoch(self, runner):
        pass

    def before_iter(self, runner):
        pass

    def after_iter(self, runner):
        pass

    def before_val_epoch(self, runner):
        pass

    def after_val_epoch(self, runner):
        pass

    def before_val_iter(self, runner):
        pass

    def after_val_iter(self, runner):
        pass

    def before_test_epoch(self, runner):
        pass

    def after_test_epoch(self, runner):
        pass

    def before_test_iter(self, runner):
        pass

    def after_test_iter(self, runner):
        pass
