import argparse
import os


def args_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument('--model', default='dsnet', type=str, help='model name')
    parser.add_argument('-batch_size', '--batch_size', default=1, type=int, help='Batch size')
    parser.add_argument('--lr', default=2e-4, type=float, help='base learning rate')
    parser.add_argument('--weight_decay', default=1e-4, type=float)
    parser.add_argument('--num_epochs', default=100, type=int, help='training epochs')
    parser.add_argument('--region_fusion_start_epoch', default=0, type=int, help='warm-up epochs used in rfnet')

    #### System setting
    parser.add_argument('--seed', default=1037, type=int, help='random seed')
    parser.add_argument('--gpu', type=str, default='2', help='GPU to use')

    #### Option-choice setting
    parser.add_argument('--mask_type', default='idt', type=str, help='training settings: pdt or idt')
    parser.add_argument('--use_pretrain', action='store_true', default=False, help='whether use pretrained model')
    parser.add_argument('--use_passion', action='store_true', default=False, help='whether use passion')
    parser.add_argument('--use_valid', action='store_true', default=False, help='whether use validation')

    #### Path setting
    parser.add_argument('--dataname', default='BRATS2023', type=str, help='stored dataset name')
    parser.add_argument('--datapath', default='BRATS2023_Training_none_npy', type=str, help='stored dataset path (ralative to datarootPath)')
    parser.add_argument('--imbmrpath1', default='brats_split/Brats2023_Client_1num23_alpha0.1_8531_mode5555.csv', type=str,
                        help='Client1 csv path')
    parser.add_argument('--imbmrpath2', default='brats_split/Brats2023_Client_2num23_alpha0.1_8531_mode5555.csv', type=str,
                        help='Client2 csv path')
    parser.add_argument('--imbmrpath3', default='brats_split/Brats2023_Client_3num23_alpha0.1_8531_mode5555.csv', type=str,
                        help='Client3 csv path')
    parser.add_argument('--imbmrpath4', default='brats_split/Brats2023_Client_4num23_alpha0.1_8531_mode5555.csv', type=str,
                        help='Client4 csv path')
    parser.add_argument('--imbmrpath5', default='brats_split/Brats2023_Client_5num23_alpha0.1_8531_mode5555.csv', type=str,
                        help='Client5 csv path')
    parser.add_argument('--imbmrpath6', default='brats_split/Brats2023_Client_6num23_alpha0.1_8531_mode5555.csv', type=str,
                        help='Client6 csv path')
    parser.add_argument('--imbmrpath7', default='brats_split/Brats2023_Client_7num23_alpha0.1_8531_mode5555.csv', type=str,
                        help='Client7 csv path')
    parser.add_argument('--imbmrpath8', default='brats_split/Brats2023_Client_8num23_alpha0.1_8531_mode5555.csv', type=str,
                        help='Client8 csv path')
    parser.add_argument('--imbmrpath9', default='brats_split/Brats2023_Client_9num23_alpha0.1_8531_mode5555.csv',
                        type=str,
                        help='Client9 csv path')
    parser.add_argument('--imbmrpath10', default='brats_split/Brats2023_Client_10num23_alpha0.1_8531_mode5555.csv',
                        type=str,
                        help='Client10 csv path')
    parser.add_argument('--imbmrpath11', default='brats_split/Brats2023_Client_11num23_alpha0.1_8531_mode5555.csv',
                        type=str,
                        help='Client11 csv path')
    parser.add_argument('--imbmrpath12', default='brats_split/Brats2023_Client_12num23_alpha0.1_8531_mode5555.csv',
                        type=str,
                        help='Client12 csv path')
    parser.add_argument('--imbmrpath13', default='brats_split/Brats2023_Client_13num23_alpha0.1_8531_mode5555.csv',
                        type=str,
                        help='Client13 csv path')
    parser.add_argument('--imbmrpath14', default='brats_split/Brats2023_Client_14num23_alpha0.1_8531_mode5555.csv',
                        type=str,
                        help='Client14 csv path')
    parser.add_argument('--imbmrpath15', default='brats_split/Brats2023_Client_15num23_alpha0.1_8531_mode5555.csv',
                        type=str,
                        help='Client15 csv path')
    parser.add_argument('--imbmrpath16', default='brats_split/Brats2023_Client_16num23_alpha0.1_8531_mode5555.csv',
                        type=str,
                        help='Client16 csv path')
    parser.add_argument('--imbmrpath17', default='brats_split/Brats2023_Client_17num23_alpha0.1_8531_mode5555.csv',
                        type=str,
                        help='Client17 csv path')
    parser.add_argument('--imbmrpath18', default='brats_split/Brats2023_Client_18num23_alpha0.1_8531_mode5555.csv',
                        type=str,
                        help='Client18 csv path')
    parser.add_argument('--imbmrpath19', default='brats_split/Brats2023_Client_19num23_alpha0.1_8531_mode5555.csv',
                        type=str,
                        help='Client19 csv path')
    parser.add_argument('--imbmrpath20', default='brats_split/Brats2023_Client_20num23_alpha0.1_8531_mode5555.csv',
                        type=str,
                        help='Client20 csv path')
    parser.add_argument('--imbmrpath21', default='brats_split/Brats2023_Client_21num23_alpha0.1_8531_mode5555.csv',
                        type=str,
                        help='Client21 csv path')
    parser.add_argument('--imbmrpath22', default='brats_split/Brats2023_Client_22num23_alpha0.1_8531_mode5555.csv',
                        type=str,
                        help='Client22 csv path')
    parser.add_argument('--imbmrpath23', default='brats_split/Brats2023_Client_23num23_alpha0.1_8531_mode5555.csv',
                        type=str,
                        help='Client23 csv path')

    parser.add_argument('--savepath', default='outputs/Brats2023_23clients_idt_dsnet_bs1_epoch300_lr2e-4_8531_mode5555_FedNorm', type=str, help='output path')
    parser.add_argument('--resume', default=None, type=str, help='pretrained model path')
    parser.add_argument('--sequence', type=int, default=0, help='sequence learning')
    parser.add_argument('--relearning', type=int, default=0, help='re-learning')
    parser.add_argument('--relearning_round', type=int, default=10, help='sequence learning')
    parser.add_argument('--Gradient_Conflict_Technech', type=int, default=1, help='Ours fl methods')
    parser.add_argument('--topk', type=int, default=0, help='topk conflict mitigate')
    parser.add_argument('--topk_ratio', type=float, default=0.01, help='topk conflict mitigate rate')
    # GC methods
    parser.add_argument('--MGDA', type=int, default=0, help='NIPS2018')
    parser.add_argument('--PCGrad', type=int, default=0, help='NIPS2020')
    parser.add_argument('--CAGrad', type=int, default=0, help='NIPS2021')
    parser.add_argument('--NashMTL', type=int, default=0, help='ICML2022')
    parser.add_argument('--FairGrad', type=int, default=0, help='ICML2024')

    # Optimization Strategy
    parser.add_argument('--OGM', type=int, default=0, help='OGM-GE')
    parser.add_argument('--modulation_starts', type=int, default=0, help='OGM-GE')
    parser.add_argument('--modulation_ends', type=int, default=300, help='OGM-GE')
    parser.add_argument('--AGM', type=int, default=0, help='AGM')
    parser.add_argument('--ReconBoost', type=int, default=0, help='ReconBoost')

    # for FL
    parser.add_argument('--n_clients', type=int, default=23, help='number of users')
    parser.add_argument('--runs', type=int, default=1, help='training seed')
    parser.add_argument('--local_ep', type=int, default=1, help='local epoch')
    parser.add_argument('--exp', type=str, default='FedAVG', help='experiment name')
    parser.add_argument('--test', type=int, default=0, help='test')

    # dsnet_visual
    parser.add_argument('--dsnet_observe', type=int, default=1,
                        help='whether log DSNet observation variables')
    parser.add_argument('--dsnet_obs_interval', type=int, default=20,
                        help='log loss/feature observations every N iterations')
    parser.add_argument('--dsnet_loo_interval', type=int, default=50,
                        help='run leave-one-out modality observation every N iterations')
    parser.add_argument('--dsnet_feature_min_voxels', type=int, default=20,
                        help='minimum voxels for class-wise feature prototype observation')
    parser.add_argument('--vis_test', type=int, default=1,
                        help='whether visualize test prediction and DSNet fusion alpha maps')
    parser.add_argument('--vis_test_num', type=int, default=3,
                        help='number of test subjects to visualize for each modality mask')

    # region weight
    parser.add_argument('--dsnet_region_fusion', type=int, default=0,
                        help='whether use region-aware mask-conditioned fusion gate for DSNet')
    parser.add_argument('--dsnet_fusion_hidden_dim', type=int, default=32,
                        help='hidden channels of DSNet region fusion gate')
    parser.add_argument('--dsnet_mask_emb_dim', type=int, default=8,
                        help='mask embedding dimension of DSNet region fusion gate')

    # server method
    parser.add_argument('--dsnet_geo_perturb', type=int, default=0,
                        help='use geometry-guided feature perturbation for DSNet')

    # Compare Methods
    parser.add_argument(
        '--dsnet_compare_method',
        type=str,
        default='fednorm',
        choices=[
            'fedavg',
            'fednorm',
            'fedamm',
            'fedcmi',
            'bmsfed',
            'bmsfed_strict',
            'ours',
            'geo_local_compare',
            'hetero_fl_compare',
        ],
        help='DSNet comparison FL methods'
    )
    # FL methods
    parser.add_argument('--fednorm_beta', type=float, default=0.5,
                        help='FedNorm+ interpolation beta, paper selects 0.5 for mixed-modality setting')

    parser.add_argument('--fedamm_lambda_mb', type=float, default=0.1,
                        help='FedAMM intra-client modal balance loss weight')

    parser.add_argument('--fedamm_lambda_mc', type=float, default=0.01,
                        help='FedAMM inter-client modal-combination loss weight')

    parser.add_argument('--fedcmi_kappa', type=float, default=1e-3,
                        help='FedCMI response distillation weight, paper uses kappa=1e-3')

    parser.add_argument('--bmsfed_modal_drop', type=float, default=0.2,
                        help='BMSFed-style modality selection/drop ratio')

    parser.add_argument('--bmsfed_client_frac', type=float, default=1.0,
                        help='fraction of clients/modalities selected by BMSFed each round')

    parser.add_argument('--bmsfed_chi', type=float, default=1.0,
                        help='imbalance threshold chi used in BMSFed selection')

    parser.add_argument('--bmsfed_tau', type=float, default=1.0,
                        help='temperature for prototype-distance classifier in modal enhancement')

    parser.add_argument('--bmsfed_probe_batches', type=int, default=1,
                        help='number of mini-batches used to estimate gradients/prototypes/rho before selection')

    # geo+local
    parser.add_argument(
        '--geo_local_method',
        type=str,
        default='fairgrad',
        choices=[
            'ogm',
            'agm',
            'mmpareto',
            'passion',
            'mgda',
            'pcgrad',
            'cagrad',
            'nashmtl',
            'fairgrad',
        ],
        help='local modality/task balancing method used with geo perturbation'
    )

    parser.add_argument(
        '--gc_task_per_step',
        type=int,
        default=4,
        help='number of samples used to form task losses for local multi-task gradient correction'
    )

    parser.add_argument(
        '--agm_alpha',
        type=float,
        default=0.5,
        help='alpha used in AGM-style modality modulation'
    )

    parser.add_argument(
        '--ogm_scale_shared',
        type=int,
        default=0,
        help='whether also scale shared DSNet gradients in OGM/AGM; default only scales modality-specific norm parameters'
    )
    parser.add_argument(
        '--mmpareto_gamma',
        type=float,
        default=1.1,
        help='rescale factor gamma in MMPareto; paper requires gamma > 1'
    )
    parser.add_argument(
        '--temp',
        type=float,
        default=1.0,
        help='temperature used in PASSION pixel-wise self-distillation'
    )

    # FL+seqback+regionweight+sd
    parser.add_argument(
        '--hetero_fl_method',
        type=str,
        default='feddyn',
        choices=[
            'fedprox',
            'scaffold',
            'feddyn',
            'fedsam',
            'feddc',
            'fedclam',
        ],
        help='heterogeneous federated learning method combined with seqback-regionweight-sd'
    )

    parser.add_argument(
        '--fedprox_mu',
        type=float,
        default=0.01,
        help='mu for FedProx proximal term'
    )

    parser.add_argument(
        '--fedprox_equal_avg',
        type=int,
        default=0,
        help='1: use equal average as Algorithm 2; 0: use sample-size weighted average for consistency with existing FL baselines'
    )

    parser.add_argument(
        '--scaffold_global_lr',
        type=float,
        default=1.0,
        help='global step size eta_g in SCAFFOLD'
    )

    parser.add_argument(
        '--scaffold_option',
        type=str,
        default='ii',
        choices=['ii'],
        help='SCAFFOLD client control update option; option ii reuses local updates'
    )

    parser.add_argument(
        '--feddyn_alpha',
        type=float,
        default=0.01,
        help='alpha for FedDyn dynamic regularization'
    )

    parser.add_argument(
        '--fedsam_rho',
        type=float,
        default=0.05,
        help='perturbation radius rho for FedSAM local SAM optimizer'
    )

    parser.add_argument(
        '--fedsam_global_lr',
        type=float,
        default=1.0,
        help='global step size eta_g for FedSAM server update'
    )

    parser.add_argument(
        '--feddc_alpha',
        type=float,
        default=0.01,
        help='alpha for FedDC local drift penalty'
    )

    parser.add_argument(
        '--fedclam_alpha',
        type=float,
        default=1.0,
        help='dampening exponent alpha in FedCLAM'
    )

    parser.add_argument(
        '--fedclam_beta',
        type=float,
        default=1.0,
        help='sigmoid steepness beta/k in FedCLAM'
    )

    parser.add_argument(
        '--fedclam_server_lr',
        type=float,
        default=1.0,
        help='server learning rate for FedCLAM aggregation'
    )

    parser.add_argument(
        '--fedclam_use_fim',
        type=int,
        default=1,
        help='1: use full FedCLAM with FIM loss; 0: use CLAM aggregation only'
    )

    parser.add_argument(
        '--fedclam_lambda_fim',
        type=float,
        default=1e-2,
        help='lambda_FIM for Foreground Intensity Matching loss'
    )

    parser.add_argument(
        '--fedclam_fim_warmup',
        type=int,
        default=0,
        help='rounds before enabling FIM when fim_rampup is disabled'
    )

    parser.add_argument(
        '--fedclam_fim_rampup',
        type=int,
        default=0,
        help='1: linearly ramp lambda_FIM from 0 to 0.1 as original source style'
    )

    parser.add_argument(
        '--fedclam_equal_avg',
        type=int,
        default=0,
        help='1: equal average speed vectors; 0: sample-count weighted aggregation'
    )

    parser.add_argument(
        '--fedclam_val_mask_mode',
        type=str,
        default='all15',
        choices=['full', 'all15', 'valid4'],
        help='fixed validation masks used for FedCLAM val loss'
    )
    parser.add_argument(
        '--fedclam_proxy_train_samples',
        type=int,
        default=10,
        help='number of local training samples used as proxy validation set for FedCLAM'
    )
    parser.add_argument(
        "--fedclam_proxy_mask_mode",
        type=str,
        default="sample",
        choices=["sample", "subsets"],
        help="mask mode for FedCLAM proxy evaluation: original sample mask or its available submasks"
    )

    parser.add_argument(
        "--fedclam_proxy_include_full",
        type=int,
        default=1,
        help="whether to include the original full available mask when using subset proxy evaluation"
    )

    parser.add_argument(
        "--fedclam_add_geo_loss",
        type=int,
        default=0,
        help="whether to add global geometry-guided feature perturbation loss to FedCLAM local training"
    )

    parser.add_argument(
        "--fedclam_geo_w",
        type=float,
        default=1.0,
        help="weight of geo loss in FedCLAM local training"
    )

    parser.add_argument(
        "--dsnet_geo_topk",
        type=int,
        default=5,
        help="top-k eigen directions used in global geometry aggregation"
    )
    parser.add_argument(
        '--fedclam_normalize_speed',
        type=int,
        default=1,
        help='1: normalize beta_i and (1-tau_i) in FedCLAM aggregation to avoid update amplification'
    )
    parser.add_argument(
        '--test_case_name',
        default="BraTS2021_00691",
        type=str,
        help='Only test and save visualization for a specific case, e.g. BraTS2021_01160'
    )

    args = parser.parse_args()

    args.datarootPath = '/data'
    args.datasetPath = os.path.abspath(os.path.join(args.datarootPath,args.datapath))

    #### Note: 3D Segmentation transform for BraTS
    args.train_transforms = 'Compose([RandCrop3D((80,80,80)), RandomRotion(10), RandomIntensityChange((0.1,0.1)), RandomFlip(0), NumpyType((np.float32, np.int64)),])'
    args.test_transforms = 'Compose([NumpyType((np.float32, np.int64)),])'
    return args

