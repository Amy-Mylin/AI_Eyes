globalThis.DEMO = {
  "schema": "ai-eyes-recorded-competition-assets.v1",
  "sourceSession": "classroom_live_20261115T064209Z_62d5",
  "sessionStartSdkLocal": "2026-11-15T14:42:10.932+08:00",
  "depthScaleMPerUnit": 0.0010000000474974513,
  "depthLegend": {
    "rangeM": [
      0.3,
      4.0
    ],
    "nearColor": "橙色",
    "farColor": "蓝色",
    "missingColor": "深灰色",
    "missingRaw": [
      0,
      65535
    ],
    "validOutsideRange": "截到色标两端，不作为缺测"
  },
  "frames": [
    {
      "seq": 3435,
      "rgb": "assets/f3435_rgb.jpg",
      "depth": "assets/f3435_depth.png",
      "rawDepth": "assets/f3435_z16.png",
      "overlay": null,
      "bbox": null,
      "bboxCoordinates": "D435i深度原像素[x0,y0,x1,y1]",
      "depthM": null,
      "depthMeaning": "镜头中央近可见表面的轴向深度，非脚前或通行许可",
      "state": "unknown",
      "text": "正在补充观察，通路仍待确认",
      "spoken": null,
      "receipt": null,
      "latencyMs": null,
      "playedMs": null,
      "offsetS": 229.096,
      "capturedAtLocal": "2026-11-15T14:46:00.028+08:00",
      "captureClock": "timestamp_domain.global_time",
      "sourceNs": 76982411261682,
      "sourceEpoch": 1,
      "depthFrame": 3434,
      "colorFrame": 3437,
      "depthTimestampMs": 1794725160028.633,
      "colorTimestampMs": 1794725160028.7542,
      "validDepthPercent": 84.0,
      "movementPermission": false,
      "projection": null,
      "sourceSha256": {
        "rgb": "189128ab460a0121e7119e164997bf38836e15c6bb1abf650d559073aa15736e",
        "z16": "8bd683f688c2b73eff02be06998dbe37891140bdca8b3a59beaed3293453381c"
      }
    },
    {
      "seq": 3439,
      "rgb": "assets/f3439_rgb.jpg",
      "depth": "assets/f3439_depth.png",
      "rawDepth": "assets/f3439_z16.png",
      "overlay": "assets/f3439_rgb_audited_overlay.png",
      "bbox": [
        323,
        320,
        357,
        395
      ],
      "bboxCoordinates": "D435i深度原像素[x0,y0,x1,y1]",
      "depthM": 1.176,
      "depthMeaning": "镜头中央近可见表面的轴向深度，非脚前或通行许可",
      "state": "blocked",
      "text": "前方近处有障碍，请停下。",
      "spoken": "停！",
      "receipt": "completed",
      "latencyMs": 212.3,
      "playedMs": 392.8,
      "offsetS": 229.363,
      "capturedAtLocal": "2026-11-15T14:46:00.295+08:00",
      "captureClock": "timestamp_domain.global_time",
      "sourceNs": 76982675314428,
      "sourceEpoch": 1,
      "depthFrame": 3438,
      "colorFrame": 3441,
      "depthTimestampMs": 1794725160295.4932,
      "colorTimestampMs": 1794725160295.6143,
      "validDepthPercent": 85.9,
      "movementPermission": false,
      "projection": {
        "insideColorPoints": 1326,
        "sourceBoxPoints": 1340,
        "uniqueOverlayPixels": 1326,
        "meaning": "审核投影的本帧近差点，不是椅子轮廓或彩色图通行框"
      },
      "sourceSha256": {
        "rgb": "1eb42e3e037fba364db6ec642fcee88199a543f23337be338109312a87562007",
        "z16": "59fd51a2b6014af067bd6854983f26b48b9c7ffc39c25b38241f3470e730640b"
      }
    },
    {
      "seq": 3580,
      "rgb": "assets/f3580_rgb.jpg",
      "depth": "assets/f3580_depth.png",
      "rawDepth": "assets/f3580_z16.png",
      "overlay": null,
      "bbox": [
        282,
        429,
        359,
        453
      ],
      "bboxCoordinates": "D435i深度原像素[x0,y0,x1,y1]",
      "depthM": 0.883,
      "depthMeaning": "镜头中央近可见表面的轴向深度，非脚前或通行许可",
      "state": "blocked",
      "text": "前方近处有障碍，请停下。",
      "spoken": "停！",
      "receipt": "cancelled",
      "latencyMs": 98.8,
      "playedMs": 64.2,
      "offsetS": 238.77,
      "capturedAtLocal": "2026-11-15T14:46:09.702+08:00",
      "captureClock": "timestamp_domain.global_time",
      "sourceNs": 76992077917890,
      "sourceEpoch": 1,
      "depthFrame": 3579,
      "colorFrame": 3582,
      "depthTimestampMs": 1794725169702.4333,
      "colorTimestampMs": 1794725169702.5544,
      "validDepthPercent": 83.3,
      "movementPermission": false,
      "projection": null,
      "sourceSha256": {
        "rgb": "a21d746a7a8a617fc67c00a3192f493fa9bd9a270e00ad209121721368da90f8",
        "z16": "f379947cb92871e08537168c317c816f243814aa714e2f841d5122faff84f7ab"
      }
    }
  ],
  "scene": {
    "image": "assets/gaussian_f00055.png",
    "referenceImage": "assets/scene_rgb_f00055.png",
    "video": "assets/pointcloud_gaussian_comparison.mp4",
    "sourceBatch": "20261109_165408",
    "captureStartedAtLocal": "2026-11-09T16:54:08.109465+08:00",
    "frameId": "f00055",
    "frameCapturedAtLocal": "2026-11-09T16:54:38.461+08:00",
    "frameCaptureClock": "timestamp_domain.system_time",
    "kind": "已存真实RGB-D的离线高斯渲染",
    "separateFromWearableSession": true,
    "videoKind": "11/9独立场景点云与高斯同轨迹离线对照，非佩戴会话同步",
    "sourceSha256": {
      "render": "782ac5618eee4d8a387de84ee06f893d49a2e1bc75f1f188eaab2bfd0a63d4db",
      "rgbReference": "1a9160d2b49ec581c355efc4b1c7e81a099f609683f5da86f8b741d37622b661",
      "video": "ff0f5716d74cad343b68c1ac38d5cd9f59f1cf474b584ea88cda308812d27dc6"
    }
  }
};
