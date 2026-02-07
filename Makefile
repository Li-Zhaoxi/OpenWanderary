.DEFAULT_GOAL := warn

pip_source = https://pypi.tuna.tsinghua.edu.cn/simple

warn:
	@echo "Please run 'make <target>' to build the project."

rely:
	set -ex; \
	pip3 install -r requirements.txt -i $(pip_source); \
	pre-commit install; \
	bash build_3rdpary.sh; \
	git lfs fetch --all; \
	git lfs pull;

download:
	bash tests/test_data/models/download_models.sh;

debug:
	cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug; \
	make -j6 -C build/;

release:
	cmake -S . -B build_release -DCMAKE_BUILD_TYPE=Release; \
	make -j6 -C build_release/;

install_release:
	cmake --install build_release;
