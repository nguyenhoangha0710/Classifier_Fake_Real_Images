@echo off
REM Sua 3 duong dan duoi cho dung may roi bam dup file nay
set CKPT=D:\LLM\LVLM\MLLM_detect_fake_image\checkpoints\b8_dinov3_gap_pix\seed42\best.pt
set DINOV3_WEIGHTS=D:\LLM\LVLM\MLLM_detect_fake_image\checkpoints\dinov3
set DINOV3_REPO=D:\LLM\LVLM\MLLM_detect_fake_image\checkpoints\dinov3_repo

cd /d %~dp0
python app.py --checkpoint "%CKPT%" --dinov3-weights "%DINOV3_WEIGHTS%" --dinov3-repo "%DINOV3_REPO%"
pause
