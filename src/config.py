"""Default hyper-parameters. Override from the command line with --set key=value."""
DEFAULTS = dict(
    size=512,          # input resolution (proposal: 512x512)
    batch_size=16,
    epochs_head=5, lr_head=1e-3,     # stage 1
    epochs_ft=20, lr_ft=1e-5,        # stage 2 (small learning rate)
    patience=4,        # early stopping on validation AUC
    workers=2,
    n_boot=1000,       # bootstrap resamples
    seeds=(0, 1, 2),   # three random seeds
    pretrained=True,
)


def parse_overrides(pairs):
    cfg = dict(DEFAULTS)
    for p in pairs or []:
        k, v = p.split("=", 1)
        if k == "seeds":
            cfg[k] = tuple(int(s) for s in v.split(","))
        elif v.lower() in ("true", "false"):
            cfg[k] = v.lower() == "true"
        else:
            try:
                cfg[k] = int(v)
            except ValueError:
                cfg[k] = float(v)
    return cfg
