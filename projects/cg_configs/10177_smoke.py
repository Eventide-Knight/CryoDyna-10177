_base_ = ["./10177_local.py"]

work_dir_name = "10177/cg_smoke_test"
do_ref_init = False

trainer = dict(
    max_epochs=1,
    devices=1,
    precision="32",
    check_val_every_n_epoch=1,
    limit_train_batches=10,
    limit_val_batches=5,
)
