import shutil

dataset_attr = dict(
    dataset_dir="data_10177/dataset_trimer_61929_ptcls",
    starfile_path="data_10177/dataset_trimer_61929_ptcls/preprocessed.star",
    apix=1.067,
    side_shape=384,
    ref_pdb_path="data_10177/6cm9_C3_rename_clean_centered.pdb",
    ref_cg_pdb_path="projects/struct_prior/10177/MIN/min.pdb",
)

work_dir_name = "10177"
cg_attr = dict(
    dssp=shutil.which("mkdssp"),
    ssc=0.5,
)
extra_input_data_attr = dict(
    nma_path="",
    use_domain=False,
    domain_path=None,
    ckpt_path="10177/cg_10177_local_0/0079_0077360/ckpt.pt",
)

data_process = dict(
    down_side_shape=256,
    mask_rad=1.0,
    low_pass_bandwidth=10,
)

data_loader = dict(
    train_batch_per_gpu=64,
    val_batch_per_gpu=64,
    workers_per_gpu=4,
)

seed = 1
exp_name = "resume"
eval_mode = False
do_ref_init = False

gmm = dict(tunable=False)
knn_num = 32

model = dict(
    model_type="VAE",
    input_space="real",
    ctf="v2",
    model_cfg=dict(
        encoder_cls="MS-GAT",
        decoder_cls="metaGNN",
        e_hidden_dim=(512, 256, 128, 128),
        z_dim=64,
        latent_dim=32,
        attention_layer=2,
        d_hidden_dim=(256, 512),
        e_hidden_layers=4,
        d_hidden_layers=2,
        is_CG=True,
    ),
)

loss = dict(
    nonbonded_cutoff=12,
    mask_rad_for_image_loss=0.9375,
    gmm_cryoem_weight=1.0,
    bonded_weight=1.0,
    angle_weight=1.0,
    torsion_weight=1.0,
    improper_weight=1.0,
    nonbonded_weight=1.0,
    Morse_a=1.0,
    intra_chain_cutoff=12.0,
    inter_chain_cutoff=0.0,
    intra_chain_res_bound=None,
    dist_weight=1.0,
    dist_keep_ratio=0.99,
)

optimizer = dict(lr=1e-4)

analyze = dict(cluster_k=10, skip_umap=True)

runner = dict(log_every_n_step=100)

trainer = dict(
    max_epochs=50,
    devices=1,
    precision="32",
    check_val_every_n_epoch=5,
)
