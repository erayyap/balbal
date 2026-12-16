"""Speed flags (all default OFF). Call set_flags with comma-separated names."""

FLAGS = set()


def set_flags(s):
    FLAGS.clear()
    FLAGS.update(x for x in (s or "").split(",") if x)


def on(n):
    return n in FLAGS
