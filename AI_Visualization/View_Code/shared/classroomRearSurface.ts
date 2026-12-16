export type RearSurface = {
  sourceRef: string;
  roi: [number, number, number, number];
  distanceM: number | null;
  state: 'surface' | 'unknown';
};

// ROI 使用深度图原生像素的半开区间；只接纳本帧盒端观测。
export function validRearSurface(value: unknown, sourceRef: string): value is RearSurface {
  if (typeof value !== 'object' || value === null) return false;
  const surface = value as Partial<RearSurface>;
  if (surface.sourceRef !== sourceRef
    || !Array.isArray(surface.roi) || surface.roi.length !== 4
    || !surface.roi.every(Number.isSafeInteger)
    || (surface.state !== 'surface' && surface.state !== 'unknown')
    || (surface.distanceM !== null
      && !(typeof surface.distanceM === 'number'
        && Number.isFinite(surface.distanceM) && surface.distanceM > 0))) return false;
  const [x0, y0, x1, y1] = surface.roi;
  return x0 >= 0 && y0 >= 0 && x1 > x0 && y1 > y0 && x1 <= 640 && y1 <= 480;
}
