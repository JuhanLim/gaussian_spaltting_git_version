#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#

import os
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim  # L1 손실과 SSIM 손실 함수
from gaussian_renderer import render, network_gui  # 렌더링 및 GUI 관련 함수
import sys
from scene import Scene, GaussianModel  # 장면과 가우시안 모델
from utils.general_utils import safe_state, get_expon_lr_func  # 유틸리티 함수
import uuid
from tqdm import tqdm  # 진행 바
from utils.image_utils import psnr  # PSNR 계산
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams

# TensorBoard 사용 가능 여부 확인
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

# 최적화된 SSIM 계산 가능 여부 확인
try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
except:
    FUSED_SSIM_AVAILABLE = False

# Sparse Adam 옵티마이저 가능 여부 확인
try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):
    """
    메인 학습 루프
    
    Args:
        dataset: 학습 데이터셋 정보
        opt: 최적화 파라미터
        pipe: 렌더링 파이프라인 파라미터
        testing_iterations: 테스트할 반복 횟수 (예: [7000, 30000])
        saving_iterations: 모델 저장할 반복 횟수
        checkpoint_iterations: 체크포인트 저장할 반복 횟수
        checkpoint: 이전 체크포인트 경로 (재개학습용)
        debug_from: 디버그 시작 반복 횟수
    """

    # Sparse Adam을 사용하려고 하는데 설치되지 않았으면 종료
    if not SPARSE_ADAM_AVAILABLE and opt.optimizer_type == "sparse_adam":
        sys.exit(f"Trying to use sparse adam but it is not installed, please install the correct rasterizer using pip install [3dgs_accel].")

    # 초기화
    first_iter = 0  # 처음 시작하는 반복 횟수
    tb_writer = prepare_output_and_logger(dataset)  # TensorBoard 로거 설정
    
    # 가우시안 모델 생성 및 초기화
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)  # 장면에 카메라와 가우시안 배치
    gaussians.training_setup(opt)  # 학습을 위한 옵티마이저 설정
    
    # 이전 체크포인트가 있으면 로드 (재개학습)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    # 배경 색상 설정 (흰색 또는 검은색)
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    # CUDA 이벤트로 시간 측정
    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    # Sparse Adam 사용 여부 결정
    use_sparse_adam = opt.optimizer_type == "sparse_adam" and SPARSE_ADAM_AVAILABLE 
    
    # 깊이 정규화 가중치를 반복에 따라 지수적으로 변화시키는 함수
    depth_l1_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final, max_steps=opt.iterations)

    # 학습용 카메라 목록 준비 (매 에포크마다 섞임)
    viewpoint_stack = scene.getTrainCameras().copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))
    
    # 손실값의 이동 평균 (로깅용)
    ema_loss_for_log = 0.0
    ema_Ll1depth_for_log = 0.0

    # 진행 바 설정
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    
    # ========== 메인 학습 루프 ==========
    for iteration in range(first_iter, opt.iterations + 1):
        
        # ========== 네트워크 GUI 처리 ==========
        # GUI 클라이언트와 연결 시도
        if network_gui.conn == None:
            network_gui.try_connect()
        
        # GUI가 연결되어 있으면 요청 처리
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                # GUI로부터 커스텀 카메라, 학습 여부 등 수신
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                
                if custom_cam != None:
                    # 커스텀 카메라로 렌더링하여 GUI 표시
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifier=scaling_modifer, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                
                # 렌더링 이미지 GUI로 전송
                network_gui.send(net_image_bytes, dataset.source_path)
                
                # 학습을 계속하려면 루프 탈출
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        # 반복 시작 시간 기록
        iter_start.record()

        # ========== 학습률 업데이트 ==========
        gaussians.update_learning_rate(iteration)

        # ========== SH(Spherical Harmonics) 계수 증가 ==========
        # 1000 반복마다 SH 계수의 차수를 하나씩 증가
        # (점진적으로 더 복잡한 색상 표현 학습)
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # ========== 무작위 카메라 선택 ==========
        if not viewpoint_stack:
            # 카메라 스택이 비었으면 재설정 (무작위 순서로 섞음)
            viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_indices = list(range(len(viewpoint_stack)))
        
        # 카메라 목록에서 무작위로 하나 선택
        rand_idx = randint(0, len(viewpoint_indices) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)
        vind = viewpoint_indices.pop(rand_idx)

        # ========== 디버그 모드 설정 ==========
        if (iteration - 1) == debug_from:
            pipe.debug = True

        # ========== 배경 색상 결정 ==========
        # 무작위 배경 사용 여부에 따라 배경 설정
        bg = torch.rand((3), device="cuda") if opt.random_background else background

        # ========== 렌더링 ==========
        # 선택된 카메라 시점에서 가우시안 스플래팅 렌더링
        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)
        image = render_pkg["render"]  # 렌더링된 이미지
        viewspace_point_tensor = render_pkg["viewspace_points"]  # 뷰스페이스 좌표
        visibility_filter = render_pkg["visibility_filter"]  # 보이는 점 마스크
        radii = render_pkg["radii"]  # 각 가우시안의 반지름

        # ========== 알파 마스크 적용 ==========
        # 배경 제거 마스크가 있으면 적용
        if viewpoint_cam.alpha_mask is not None:
            alpha_mask = viewpoint_cam.alpha_mask.cuda()
            image *= alpha_mask

        # ========== 손실 계산 ==========
        # Ground Truth 이미지 로드
        gt_image = viewpoint_cam.original_image.cuda()
        
        # L1 손실 계산 (픽셀별 절대값 차이의 평균)
        Ll1 = l1_loss(image, gt_image)
        
        # SSIM 손실 계산 (구조 유사성, 구현 최적화 여부에 따라 달라짐)
        if FUSED_SSIM_AVAILABLE:
            ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        else:
            ssim_value = ssim(image, gt_image)

        # 최종 손실: L1과 SSIM의 가중 합
        # (SSIM에 더 많은 가중치를 주면 시각적 품질 중심)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)

        # ========== 깊이 정규화 ==========
        # Monocular depth estimation과 렌더링된 깊이 비교
        Ll1depth_pure = 0.0
        if depth_l1_weight(iteration) > 0 and viewpoint_cam.depth_reliable:
            # 렌더링된 역깊이(inverse depth)
            invDepth = render_pkg["depth"]
            # Ground truth 모노큘러 역깊이
            mono_invdepth = viewpoint_cam.invdepthmap.cuda()
            # 신뢰할 수 있는 깊이 영역 마스크
            depth_mask = viewpoint_cam.depth_mask.cuda()

            # 깊이 L1 손실 계산 (마스크 적용)
            Ll1depth_pure = torch.abs((invDepth - mono_invdepth) * depth_mask).mean()
            Ll1depth = depth_l1_weight(iteration) * Ll1depth_pure
            loss += Ll1depth  # 전체 손실에 깊이 손실 추가
            Ll1depth = Ll1depth.item()  # 로깅용 값
        else:
            Ll1depth = 0

        # ========== 역전파 ==========
        # 손실에 대해 모든 파라미터의 그래디언트 계산
        loss.backward()

        # 반복 종료 시간 기록
        iter_end.record()

        # ========== 그래디언트 업데이트 및 로깅 ==========
        with torch.no_grad():
            # 손실값의 지수 이동 평균 계산 (로깅 평활화)
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_Ll1depth_for_log = 0.4 * Ll1depth + 0.6 * ema_Ll1depth_for_log

            # 진행 바 업데이트 (10 반복마다)
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}", "Depth Loss": f"{ema_Ll1depth_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # TensorBoard에 로깅 및 테스트 평가
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background, 1., SPARSE_ADAM_AVAILABLE, None, dataset.train_test_exp), dataset.train_test_exp)
            
            # 모델 저장
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            # ========== 밀집화(Densification) ==========
            # 가우시안 점의 개수를 동적으로 조정
            if iteration < opt.densify_until_iter:
                # 최대 반지름 추적 (가지치기를 위해)
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                # 밀집화 통계 추가
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                # 밀집화 및 가지치기 실행
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    # 크기 임계값: 너무 큰 가우시안 제거를 위해
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold, radii)
                
                # 일정 반복마다 투명도 초기화
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # ========== 옵티마이저 스텝 ==========
            # 노출도(exposure) 옵티마이저 스텝
            if iteration < opt.iterations:
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none = True)
                
                # 가우시안 파라미터 옵티마이저 스텝
                if use_sparse_adam:
                    # Sparse Adam: 보이는 가우시안만 업데이트
                    visible = radii > 0
                    gaussians.optimizer.step(visible, radii.shape[0])
                    gaussians.optimizer.zero_grad(set_to_none = True)
                else:
                    # 일반 Adam: 모든 파라미터 업데이트
                    gaussians.optimizer.step()
                    gaussians.optimizer.zero_grad(set_to_none = True)

            # 체크포인트 저장 (재개학습용)
            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

def prepare_output_and_logger(args):
    """
    출력 폴더 준비 및 TensorBoard 로거 설정
    
    Returns:
        tb_writer: TensorBoard SummaryWriter (사용 불가능하면 None)
    """
    if not args.model_path:
        # 모델 저장 경로 결정 (OAR 작업 ID 또는 UUID 사용)
        if os.getenv('OAR_JOB_ID'):
            unique_str = os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # 출력 폴더 생성
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    
    # 설정 파라미터를 파일에 저장
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # TensorBoard 로거 생성
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, train_test_exp):
    """
    학습 진행 상황 로깅 및 테스트 평가
    
    Args:
        tb_writer: TensorBoard 라이터
        iteration: 현재 반복 횟수
        Ll1: L1 손실값
        loss: 전체 손실값
        l1_loss: L1 손실 함수
        elapsed: 경과 시간
        testing_iterations: 테스트할 반복 횟수 목록
        scene: 장면 객체
        renderFunc: 렌더링 함수
        renderArgs: 렌더링 함수 인자
        train_test_exp: 학습-테스트 노출도 분리 여부
    """
    # TensorBoard에 손실값 기록
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # 테스트 평가 수행 (지정된 반복에서만)
    if iteration in testing_iterations:
        torch.cuda.empty_cache()  # GPU 메모리 정리
        
        # 테스트 카메라와 샘플 학습 카메라
        validation_configs = (
            {'name': 'test', 'cameras' : scene.getTestCameras()}, 
            {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]}
        )

        # 각 설정(테스트/학습)에 대해 평가
        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                
                # 각 카메라 시점에 대해 렌더링 및 평가
                for idx, viewpoint in enumerate(config['cameras']):
                    # 렌더링된 이미지
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    # Ground truth 이미지
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    
                    # 노출도 분리 모드에서는 절반만 비교
                    if train_test_exp:
                        image = image[..., image.shape[-1] // 2:]
                        gt_image = gt_image[..., gt_image.shape[-1] // 2:]
                    
                    # TensorBoard에 이미지 저장 (처음 5개만)
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    
                    # L1과 PSNR 손실 누적
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                
                # 평균 계산
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                
                # 콘솔에 결과 출력
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                
                # TensorBoard에 메트릭 기록
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        # TensorBoard에 추가 통계 기록
        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        
        torch.cuda.empty_cache()  # GPU 메모리 정리

if __name__ == "__main__":
    # ========== 커맨드 라인 인자 파싱 ==========
    parser = ArgumentParser(description="Training script parameters")
    
    # 모델, 최적화, 파이프라인 파라미터 추가
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    
    # 추가 파라미터
    parser.add_argument('--ip', type=str, default="127.0.0.1")  # GUI 서버 IP
    parser.add_argument('--port', type=int, default=6009)  # GUI 서버 포트
    parser.add_argument('--debug_from', type=int, default=-1)  # 디버그 시작 반복
    parser.add_argument('--detect_anomaly', action='store_true', default=False)  # 이상 감지
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])  # 테스트 반복
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])  # 저장 반복
    parser.add_argument("--quiet", action="store_true")  # 조용한 모드
    parser.add_argument('--disable_viewer', action='store_true', default=False)  # GUI 비활성화
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])  # 체크포인트 반복
    parser.add_argument("--start_checkpoint", type=str, default = None)  # 시작 체크포인트 경로
    
    args = parser.parse_args(sys.argv[1:])
    # 마지막 반복을 저장 반복에 추가
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # 시스템 상태 초기화 (RNG)
    safe_state(args.quiet)

    # GUI 서버 시작 및 학습 실행
    if not args.disable_viewer:
        network_gui.init(args.ip, args.port)
    
    # 이상 감지 활성화 (선택사항)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    
    # 학습 시작
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)

    # 학습 완료
    print("\nTraining complete.")