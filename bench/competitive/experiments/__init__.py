"""Resource measurement shared by the isolated experiment workers."""


def peak_rss_kib():
    # ru_maxrss may include the pandas parent before exec. VmHWM starts at exec.
    import resource
    import sys
    from pathlib import Path

    if sys.platform == "linux":
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak // 1024 if sys.platform == "darwin" else peak
