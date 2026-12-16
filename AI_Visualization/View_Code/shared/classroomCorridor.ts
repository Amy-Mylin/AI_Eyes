export type CorridorEvidence = {
  sourceRef: string;
  profileId: string;
  scope: [number, number, number, number];
  analysisHeightM: number;
  observedCells: number;
  totalCells: number;
  completeHeightCells: number;
  floorCells: number;
  missingFloorCells: number;
  missingHeightCells: number;
  blockedCells: number;
  measuredEdgeSeparationM: number | null;
  centerLine?: CenterLine | null;
  grid?: CorridorCell[][] | null;
  bodyParametersStatus?: 'pending';
  status: 'unknown';
  movementPermission: false;
};

export type CorridorCell = '已观测' | '受阻' | '未知';
export type CenterLine = {
  observedSegments: number;
  totalSegments: number;
  blockedSegments: number;
  unknownSegments: number;
  issues: {
    zNearM: number;
    zFarM: number;
    status?: 'blocked' | 'unknown';
    reasons: string[];
  }[];
};

// 原网格从近到远、x负到正；屏幕上远下近、镜头左侧朝左。
export function orientedCorridorGrid(grid: CorridorCell[][]): CorridorCell[][] {
  return grid.slice().reverse().map((row) => row.slice().reverse());
}

function validCenterLine(value: unknown, near: number, far: number): value is CenterLine {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const center = value as Partial<CenterLine>;
  const counts = [center.observedSegments, center.totalSegments,
    center.blockedSegments, center.unknownSegments];
  if (!counts.every((count) => Number.isSafeInteger(count) && count! >= 0)
    || center.totalSegments === 0
    || center.observedSegments! + center.blockedSegments! + center.unknownSegments!
      !== center.totalSegments
    || !Array.isArray(center.issues)
    || center.issues.length !== center.blockedSegments! + center.unknownSegments!) return false;
  const segmentM = (far - near) / center.totalSegments!;
  const seen = new Set<number>();
  let blockedIssues = 0;
  let unknownIssues = 0;
  for (const issue of center.issues) {
    if (typeof issue !== 'object' || issue === null
      || !Number.isFinite(issue.zNearM) || !Number.isFinite(issue.zFarM)
      || issue.zNearM < near - 0.002 || issue.zFarM > far + 0.002
      || issue.zNearM >= issue.zFarM
      || !Array.isArray(issue.reasons) || issue.reasons.length === 0
      || issue.reasons.length > 12
      || !issue.reasons.every((reason) => typeof reason === 'string'
        && reason.trim().length > 0 && reason.length <= 300)
      || (issue.status !== undefined
        && issue.status !== 'blocked' && issue.status !== 'unknown')) return false;
    const index = Math.round((issue.zNearM - near) / segmentM);
    if (index < 0 || index >= center.totalSegments! || seen.has(index)
      || Math.abs(issue.zNearM - (near + index * segmentM)) > 0.002
      || Math.abs(issue.zFarM - (near + (index + 1) * segmentM)) > 0.002) return false;
    seen.add(index);
    if (issue.status === 'blocked') blockedIssues += 1;
    if (issue.status === 'unknown') unknownIssues += 1;
  }
  return blockedIssues <= center.blockedSegments!
    && unknownIssues <= center.unknownSegments!
    && (center.issues.some((issue) => issue.status === undefined)
      || (blockedIssues === center.blockedSegments!
        && unknownIssues === center.unknownSegments!));
}

function validGrid(value: unknown, total: number, observed: number, blocked: number): value is CorridorCell[][] {
  if (!Array.isArray(value) || value.length === 0 || value.length > 100
    || !Array.isArray(value[0]) || value[0].length === 0 || value[0].length > 100
    || value.length * value[0].length !== total) return false;
  let observedCount = 0;
  let blockedCount = 0;
  for (const row of value) {
    if (!Array.isArray(row) || row.length !== value[0].length) return false;
    for (const cell of row) {
      if (cell === '已观测') observedCount += 1;
      else if (cell === '受阻') blockedCount += 1;
      else if (cell !== '未知') return false;
    }
  }
  return observedCount === observed && blockedCount === blocked;
}

function validGridCenter(
  grid: CorridorCell[][],
  center: CenterLine,
  left: number,
  right: number,
  near: number,
  far: number,
): boolean {
  if (left > 0 || right <= 0 || center.totalSegments !== grid.length) return false;
  const centerColumn = Math.floor((0 - left) / ((right - left) / grid[0].length));
  if (centerColumn < 0 || centerColumn >= grid[0].length) return false;
  const states = grid.map((row) => row[centerColumn]);
  if (states.filter((state) => state === '已观测').length !== center.observedSegments
    || states.filter((state) => state === '受阻').length !== center.blockedSegments
    || states.filter((state) => state === '未知').length !== center.unknownSegments) return false;
  const segmentM = (far - near) / center.totalSegments;
  return center.issues.every((issue) => {
    const index = Math.round((issue.zNearM - near) / segmentM);
    const state = states[index];
    return state !== '已观测'
      && (issue.status === undefined
        || issue.status === 'blocked' && state === '受阻'
        || issue.status === 'unknown' && state === '未知');
  });
}

// 地面与全高覆盖是独立原始依据；最终已观测格是其交集再排除障碍。
export function validCorridorEvidence(
  value: unknown,
  sourceRef: string,
): value is CorridorEvidence {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const evidence = value as Partial<CorridorEvidence>;
  if (evidence.sourceRef !== sourceRef
    || typeof evidence.profileId !== 'string'
    || evidence.profileId.trim().length === 0
    || evidence.profileId.length > 96
    || !Array.isArray(evidence.scope)
    || evidence.scope.length !== 4
    || !evidence.scope.every((item) => typeof item === 'number' && Number.isFinite(item))
    || typeof evidence.analysisHeightM !== 'number'
    || !Number.isFinite(evidence.analysisHeightM)
    || evidence.analysisHeightM <= 0
    || (evidence.bodyParametersStatus !== undefined
      && evidence.bodyParametersStatus !== 'pending')
    || evidence.status !== 'unknown'
    || evidence.movementPermission !== false) return false;

  const [left, right, near, far] = evidence.scope;
  if (left >= right || near < 0 || near >= far) return false;
  const countNames = [
    'observedCells', 'totalCells', 'completeHeightCells', 'floorCells',
    'missingFloorCells', 'missingHeightCells', 'blockedCells',
  ] as const;
  if (countNames.some((name) => !Number.isSafeInteger(evidence[name])
    || evidence[name]! < 0)) return false;
  const {
    observedCells, totalCells, completeHeightCells, floorCells,
    missingFloorCells, missingHeightCells, blockedCells,
  } = evidence as CorridorEvidence;
  if (totalCells === 0 || observedCells > floorCells
    || observedCells > completeHeightCells
    || observedCells + blockedCells > totalCells
    || floorCells + missingFloorCells !== totalCells
    || completeHeightCells + missingHeightCells !== totalCells
    || (evidence.centerLine != null && !validCenterLine(evidence.centerLine, near, far))
    || (evidence.grid != null
      && !validGrid(evidence.grid, totalCells, observedCells, blockedCells))
    || (evidence.centerLine && evidence.grid
      && !validGridCenter(evidence.grid, evidence.centerLine,
        left, right, near, far))) return false;
  return evidence.measuredEdgeSeparationM === null
    || (typeof evidence.measuredEdgeSeparationM === 'number'
      && Number.isFinite(evidence.measuredEdgeSeparationM)
      && evidence.measuredEdgeSeparationM > 0);
}
