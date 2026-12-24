# 基于二维显微视频的心肌细胞三维动态可视化

同济大学 · 工科导论课程实践 | Cardiomyocyte-3D

本仓库为课程源码版。显微录像及衍生素材的公开授权尚未确认，因此未附录像、纹理、模型数据或含个人信息的材料。网页为前端源码，不能直接打开演示。

## 方法与结果

- 细胞簇：逐帧提取轮廓，按搏动周期对齐至 40 个相位，比较固定厚度拉伸、圆顶和椭球近似。三种模型的相对体积降幅均为 11.36%，不能据此验证真实厚度。
- 成年心肌细胞：沿主轴测量 64 个位置的半宽，以超椭圆截面构建动态网格。ISO 样本的体积降幅在 24 相位下为 7.28%，在 64 相位下为 7.53%，差异来自极值采样。每种条件仅一段录像。

## 代码导读

| 环节 | 细胞簇 | 成年心肌细胞 |
|---|---|---|
| 分割与相位对齐 | [轮廓提取](src/01_extract_contours.py) | [半宽剖面](src/01a_adult_contours.py) |
| 三维建模 | [厚度函数](src/02_build_3d.py) | [杆状网格](src/02a_adult_build_3d.py) |
| 网页导出 | [细胞簇](src/04_export_web.py) | [成年细胞](src/04b_export_web_adult.py) |

## 环境及使用

Python 3.10+。在仓库根目录执行：

```sh
python -m pip install -r requirements.txt
python src/01_extract_contours.py --help
python src/02_build_3d.py --help
```

完整分析需另备获授权的输入。默认细胞簇录像为根目录 9-D2-2_2026-10-18-110618-0000.avi，成年录像位于 ADULT-CM_CTR_ISO_VERA/ 下，名称为 ADULT-CM_CTR.avi、ADULT-CM_ISO.avi、ADULT-CM_VERA.avi。按上表从上至下运行；细胞簇建模需分别指定 `--shape stretch`、`--shape dome` 和 `--shape ellipsoid`。成年网格默认 24 相位，另用 `--n-phase-out 64 --out output/adult64` 生成报告用序列。`check_results.py` 仅用于核对课程数据的九组结果，不是通用精度测试。

网页需要 Three.js r160（web/vendor/three.min.js）、两组导出数据和视频，以及 src/05e_texture_frames.py 生成的纹理。更换数据须重新设置标定和裁剪参数。
