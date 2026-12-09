<div align="center">
  <h1>ScaRF-SLAM🧣: Scale-Consistent Reconstruction with Feed-Forward Models and Classical Visual SLAM</h1>
  <b>IEEE Robotics and Automation Letters (RA-L) 2026</b>
  <p>
    <a href="https://yuhaozhang7.github.io" target="_blank">Yuhao Zhang</a><sup>1</sup>,
    <a href="https://yifutao.github.io/" target="_blank">Yifu Tao</a><sup>1</sup>,
    <a href="https://scholar.google.com/citations?user=ZxXBaswAAAAJ&hl=en&oi=ao" target="_blank">Frank Dellaert</a><sup>2</sup>,
    <a href="https://scholar.google.com/citations?user=BqV8LaoAAAAJ&hl=en&oi=ao" target="_blank">Maurice Fallon</a><sup>1</sup><br>
    <sup>1</sup>Dynamic Robot Systems Group, University of Oxford &nbsp;&nbsp;
    <sup>2</sup>Georgia Institute of Technology
  </p>

  [<img src="https://img.shields.io/badge/Project%20Page--4285F4?style=social&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PGcgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjMUE3M0U4IiBzdHJva2Utd2lkdGg9IjIiPjxjaXJjbGUgY3g9IjEyIiBjeT0iMTIiIHI9IjEwIi8+PHBhdGggZD0iTTIgMTJoMjBNMTIgMmExNSAxNSAwIDAgMSAwIDIwTTEyIDJhMTUgMTUgMCAwIDAgMCAyMCIvPjwvZz48L3N2Zz4=" alt="Project Page">](https://ori-drs.github.io/ScaRF-SLAM/)
  [<img src="https://img.shields.io/badge/arXiv--b31b1b?style=social&logo=arxiv" alt="Arxiv">](https://arxiv.org/abs/2606.00307)
  [<img src="https://img.shields.io/badge/IEEE%20Xplore--00629B?style=social&logo=ieee" alt="IEEE Xplore">](https://ieeexplore.ieee.org/document/11685340)
  [<img src="https://img.shields.io/badge/YouTube--red?style=social&logo=youtube" alt="YouTube">](https://www.youtube.com/watch?v=t1JDXg-N25U)
  [<img src="https://img.shields.io/badge/Bilibili--red?style=social&logo=bilibili" alt="Bilibili">](https://www.bilibili.com/video/BV1EGVz6yESn/)
  [<img src="https://img.shields.io/badge/Dataset--4285F4?style=social&logo=data:image/svg+xml;base64,PHN2ZyByb2xlPSJpbWciIHZpZXdCb3g9IjAgMCAyNCAyNCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KICA8cGF0aCBmaWxsPSIjNDI4NUY0IiBkPSJNMTIuMDEgMS40ODVjLTIuMDgyIDAtMy43NTQuMDItMy43NDMuMDQ3LjAxLjAyIDEuNzA4IDMuMDAxIDMuNzc0IDYuNjJsMy43NiA2LjU3NGgzLjc2YzIuMDgxIDAgMy43NTMtLjAyIDMuNzQyLS4wNDctLjAwNS0uMDItMS43MDgtMy4wMDEtMy43NzUtNi42MmwtMy43Ni02LjU3NHoiLz4KICA8cGF0aCBmaWxsPSIjMzRBODUzIiBkPSJNNy4yNSAzLjIxNWE3ODkuODI4IDc4OS44NjEgMCAwIDAtMy42MyA2LjMxOUwwIDE1Ljg2OGwxLjg5IDMuMjk4IDEuODg1IDMuMjk3IDMuNjItNi4zMzUgMy42MTgtNi4zMy0xLjg4LTMuMjg3QzguMSA0LjcwNCA3LjI1NSAzLjIyIDcuMjUgMy4yMTR6Ii8+CiAgPHBhdGggZmlsbD0iI0ZCQkMwNCIgZD0iTTkuNTA5IDE1Ljg2OGwtLjIwMy4zNDhjLS4xMTQuMTk4LS45NiAxLjY3Mi0xLjg4IDMuMjg3YTQyMy45MyA0MjMuOTQ4IDAgMCAxLTEuNjk4IDIuOTdjLS4wMS4wMjYgMy4yNC4wNDIgNy4yMjIuMDQyaDcuMjQ0bDEuNzk2LTMuMTU3Yy45OTItMS43MzQgMS44NS0zLjIzIDEuOTA2LTMuMzIzbC4xMDQtLjE2N2gtNy4yNDl6Ii8+Cjwvc3ZnPgo=" alt="Dataset">](https://drive.google.com/drive/folders/1yYc3ctsetFZquQLp0JlV6gAeFr_35No8)

  <img src="media/recon_demo.jpg" alt="ScaRF-SLAM reconstruction demo" width="80%">
</div>

ScaRF-SLAM is a dense visual mapping framework that combines the robustness of classical visual SLAM with the reconstruction capability of modern geometric foundation models (GFMs). Instead of relying on learned geometry for camera tracking, ScaRF-SLAM decouples localization and dense mapping: classical SLAM provides accurate, low-latency pose estimation, while GFMs are used exclusively for feed-forward depth prediction and reconstruction. By anchoring dense mapping to reliable SLAM poses and enforcing lightweight scale-consistency optimization across frames and submaps, the system achieves globally consistent, high-quality 3D reconstruction while remaining robust to limited batch sizes and loop closures.
The framework is compatible with any RGB-based SLAM configuration — including **monocular, stereo, and multi-camera systems, with or without inertial sensing** — making it practical for real-world robotics and large-scale mapping applications.

**You can take your classical visual SLAM system and wrap ScaRF-SLAM around it!**<br>
Example systems: [OpenVINS](https://github.com/rpng/open_vins/), [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3), [OpenMAVIS](https://github.com/MAVIS-SLAM/OpenMAVIS).

## 🎬 Preview 

<div align="center">
  <img alt="" src="media/slam_demo.gif" width="47%" hspace="6" vspace="6" />
  <img alt="" src="media/robot_demo.gif" width="47%" hspace="6" vspace="6" />
  <br>
  <img alt="" src="media/walk_demo.gif" width="47%" hspace="6" vspace="6" />
  <img alt="" src="media/multi_session_demo.gif" width="47%" hspace="6" vspace="6" />
</div>


## 📷 ScaRF Dataset

We evaluate ScaRF-SLAM on a real-world dataset collected at the Oxford Robotics Institute (ORI) with accurate ground-truth camera trajectories and LiDAR point clouds for quantitative evaluation ([download link](https://drive.google.com/drive/folders/1yYc3ctsetFZquQLp0JlV6gAeFr_35No8)).

<div align="center">
  <img src="media/dataset.jpg" alt="ScaRF-SLAM dataset overview" width="99%">
</div>

The dataset is recorded using the front fisheye camera and IMU of an Insta360 ONE RS 1-Inch, rigidly mounted to a LiDAR–inertial mapping system. Ground-truth poses are obtained by registering the undistorted LiDAR scans to a high-precision terrestrial laser scanner map ([more detail](https://github.com/ori-drs/ScaRF-SLAM/wiki/1.-%F0%9F%93%A5-Dataset)).

Reconstruction results at a glance:
<div align="center">
  <img src="media/scarf_global_cmp.jpg" alt="reconstruction error" width="80%">
</div>


## 🌍 Outdoor Datasets

ScaRF-SLAM also generalizes to large-scale outdoor environments and datasets with different sensor modalities, such as [KITTI](https://www.cvlibs.net/datasets/kitti/) dataset and [Oxford Spires](https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/) dataset.

<div align="center">
  <img src="media/recon_demo_outdoor.jpg" alt="ScaRF-SLAM reconstruction demo outdoor" width="99%">
</div>

## 💻 Using ScaRF-SLAM

The instructions for using ScaRF-SLAM are provided on the [wiki](https://github.com/ori-drs/ScaRF-SLAM/wiki) page.
- [📥 Dataset](https://github.com/ori-drs/ScaRF-SLAM/wiki/1.-%F0%9F%93%A5-Dataset)
- [📦 Environment Setup](https://github.com/ori-drs/ScaRF-SLAM/wiki/2.-%F0%9F%93%A6-Environment-Setup)
- [🗺️ Offline Reconstruction](https://github.com/ori-drs/ScaRF-SLAM/wiki/3.-%F0%9F%97%BA%EF%B8%8F-Offline-Reconstruction)
- [🚀 Online Reconstruction with SLAM](https://github.com/ori-drs/ScaRF-SLAM/wiki/4.-%F0%9F%9A%80-Online-Reconstruction-with-SLAM)
- [🔀 Multi-Session Mapping](https://github.com/ori-drs/ScaRF-SLAM/wiki/5.-%F0%9F%94%80-Multi%E2%80%90Session-Mapping)
- [⚙️ Configuration](https://github.com/ori-drs/ScaRF-SLAM/wiki/6.-%E2%9A%99%EF%B8%8F-Configuration)
- [📐 Evaluation](https://github.com/ori-drs/ScaRF-SLAM/wiki/7.-%F0%9F%93%90-Evaluation)


## 📄 License

This project is released under the [GNU GPL v3.0](./LICENSE). For third-party dependency licenses, refer to the repositories and packages listed in the [Environment Setup](#-environment-setup) section.

For commercial purposes, please contact the authors.


## 📚 Citation

If you find ScaRF-SLAM useful for your research, please consider citing:

```bibtex
@article{zhang2026scarfslam,
  title={{ScaRF-SLAM}: Scale-Consistent Reconstruction with Feed-Forward Models and Classical Visual {SLAM}},
  author={Zhang, Yuhao and Tao, Yifu and Dellaert, Frank and Fallon, Maurice},
  journal={IEEE Robotics and Automation Letters},
  volume={11},
  number={11},
  pages={12519--12526},
  year={2026},
  doi={10.1109/LRA.2026.3732836}
}
```
