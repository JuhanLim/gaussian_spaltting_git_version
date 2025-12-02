# yml 에서 파이썬 3.8 로 변경 

cuda - pytorch 버전 체크가 너무 심함 
-> 
# PyTorch의 cpp_extension.py 파일 백업 및 패치
cp $CONDA_PREFIX/lib/python3.8/site-packages/torch/utils/cpp_extension.py $CONDA_PREFIX/lib/python3.8/site-packages/torch/utils/cpp_extension.py.backup

# 더 정확한 패치 - 버전 체크 함수 전체를 pass로 변경
python << 'EOF'
file_path = "/home/juhan/miniconda3/envs/gaussian_splatting/lib/python3.8/site-packages/torch/utils/cpp_extension.py"

with open(file_path, 'r') as f:
    lines = f.readlines()

# _check_cuda_version 함수를 찾아서 전체를 pass로 변경
in_function = False
function_start = -1
function_indent = 0

for i, line in enumerate(lines):
    # 함수 시작 찾기
    if 'def _check_cuda_version(' in line:
        in_function = True
        function_start = i
        function_indent = len(line) - len(line.lstrip())
        print(f"Found _check_cuda_version at line {i+1}")
        continue
    
    # 함수 내부에 있고, 같은 레벨의 def나 class를 만나면 함수 끝
    if in_function:
        current_indent = len(line) - len(line.lstrip())
        # 빈 줄이 아니고, 들여쓰기가 함수와 같거나 작으면 함수 끝
        if line.strip() and current_indent <= function_indent:
            # 함수 본문을 pass로 교체
            lines[function_start] = lines[function_start].rstrip() + '\n'
            # 함수 시작 다음 줄부터 현재 줄 전까지 삭제하고 pass 추가
            indent_str = ' ' * (function_indent + 4)
            lines[function_start+1:i] = [indent_str + 'pass\n']
            print(f"Replaced function body from line {function_start+2} to {i}")
            break

with open(file_path, 'w') as f:
    f.writelines(lines)

print("\nSuccessfully patched _check_cuda_version function!")
EOF
# cuda 컴파일시 버전 오류 -> g++-10 설치
sudo apt-get install g++-10 gcc-10

# 이제 g++-10으로 다시 시도
export CC=/usr/bin/gcc-10
export CXX=/usr/bin/g++-10
export CUDAHOSTCXX=/usr/bin/g++-10
# 다시 설치 시도
pip install submodules/diff-gaussian-rasterization


# PIL 라이브러리 호환 오류 -> 패키지 설치
```
  File "/home/juhan/gaussian-splatting/scene/dataset_readers.py", line 14, in <module>
    from PIL import Image
  File "/home/juhan/miniconda3/envs/gaussian_splatting/lib/python3.8/site-packages/PIL/Image.py", line 100, in <module>
    from . import _imaging as core
ImportError: libtiff.so.5: cannot open shared object file: No such file or directory 
```
-> conda install -c conda-forge libtiff
-> 이래도 안되서, 
pip uninstall pillow -y
pip install --no-cache-dir pillow 
하니까 실행은됨. 

# cuda 버전 오류가 떠서 torch 재설치 ( cuda 12.1 에 맞춰서 )
-> 
pip install torch==2.1.2+cu121 torchvision==0.16.2+cu121 torchaudio==2.1.2+cu121 --index-url https://download.pytorch.org/whl/cu121

-> 12.1 용으로 설치하고나서, 다시 