export type GapEvidence = {
  sourceRef: string;
  span: [number, number, number, number] | null;
  currentPx: number | null;
  baselinePx: number | null;
  narrowFrames: number;
  requiredFrames: number;
  thresholdRatio: number;
  newNearFraction?: number;
  nearFrames?: number;
  reason: 'narrow' | 'occlusion' | 'pending' | 'observing' | 'held';
};

// 两个端点来自当前深度帧，间隔为多个扫描行的中位数。
export function validGap(e: GapEvidence, sourceRef: string): boolean {
  if (!e || e.sourceRef !== sourceRef
    || !['narrow', 'occlusion', 'pending', 'observing', 'held'].includes(e.reason)
    || !Number.isSafeInteger(e.narrowFrames) || e.narrowFrames < 0
    || !Number.isSafeInteger(e.requiredFrames) || e.requiredFrames < 1
    || !Number.isFinite(e.thresholdRatio) || e.thresholdRatio <= 0 || e.thresholdRatio > 1)
    return false;
  if (e.baselinePx !== null && !(Number.isFinite(e.baselinePx) && e.baselinePx > 0 && e.baselinePx < 640))
    return false;
  if (e.newNearFraction !== undefined && (!Number.isFinite(e.newNearFraction)
    || e.newNearFraction < 0 || e.newNearFraction > 1)) return false;
  if (e.nearFrames !== undefined && (!Number.isSafeInteger(e.nearFrames) || e.nearFrames < 0)) return false;
  if (e.currentPx === null)
    return e.span === null && e.narrowFrames === 0 && e.reason !== 'narrow' && e.reason !== 'pending';
  if (!Number.isFinite(e.currentPx) || e.currentPx < 0 || e.currentPx >= 640
    || !Array.isArray(e.span) || e.span.length !== 4 || !e.span.every(Number.isSafeInteger)) return false;
  const [x, y, right, otherY] = e.span;
  if (x < 0 || right <= x || right >= 640 || y < 0 || y >= 480 || y !== otherY) return false;
  if (e.reason === 'narrow' || e.reason === 'pending') {
    if (e.baselinePx === null || e.currentPx > e.baselinePx * e.thresholdRatio || e.narrowFrames < 1) return false;
    return e.reason === 'narrow' ? e.narrowFrames >= e.requiredFrames : e.narrowFrames < e.requiredFrames;
  }
  return true;
}
