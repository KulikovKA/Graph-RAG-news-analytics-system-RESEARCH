"""Построчный tqdm для Airflow без терминальных управляющих последовательностей."""

import sys
import tqdm as module

BaseTqdm = module.tqdm
BATCH = "startup"


class LogStream:
    def write(self, text):
        line = text.strip("\r\n ")
        if line:
            print(line, file=sys.stdout, flush=True)

    def flush(self):
        sys.stdout.flush()


class TaskTqdm(BaseTqdm):
    def __init__(self, *args, **kwargs):
        kwargs.update(file=LogStream(), dynamic_ncols=False, ncols=160, ascii=True,
                      mininterval=5, maxinterval=10, miniters=1, disable=False,
                      bar_format="{desc}: {percentage:3.0f}% {n_fmt}/{total_fmt} "
                                 "[{elapsed}<{remaining}, {rate_fmt}]")
        kwargs["desc"] = f"{BATCH} {kwargs.get('desc', '')}"
        super().__init__(*args, **kwargs)

    def refresh(self, *args, **kwargs):
        # set_postfix(refresh=True) штатного Run не должен печатать каждую запись.
        if getattr(self, "last_print_t", None) is not None:
            if self._time() - self.last_print_t < self.mininterval and self.n != self.total:
                return False
        return super().refresh(*args, **kwargs)


def install():
    module.tqdm = TaskTqdm
