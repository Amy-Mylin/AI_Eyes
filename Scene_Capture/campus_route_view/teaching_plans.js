// 坐标按照片中的楼层布局人工描绘。同一分部采用共同参考坐标，未做米制校准。
const box = (x, y, w, h) => [[x,y], [x+w,y], [x+w,y+h], [x,y+h]];
const area = (owner, kind, outline, label) => ({owner, kind, outline, label});
const space = (owner, kind, x, y, w, h, label) => area(owner, kind, box(x,y,w,h), label);
const rooms = (owner, edges, y, h, kind = 'room', label = '教室') =>
  edges.slice(0,-1).map((x,i) => space(owner,kind,x,y,edges[i+1]-x,h,label));
// shaft 标识同一座梯井，entrySide 指向走廊一边。只配对相邻层明确出现的同名梯井。
const shaft = (entry,id,entrySide=0) => ({...entry,shaft:entry.owner+'-'+id,entrySide});
const stair = (owner,id,entrySide,x,y,w,h) => shaft(space(owner,'stair',x,y,w,h,'楼梯'),id,entrySide);
const toilet = (owner,x,y,w,h) => space(owner,'facility',x,y,w,h,'卫生间');
const hall = (owner,x,y,w,h) => space(owner,'hall',x,y,w,h,'走廊');
const link = outline => area('shared','link',outline,'分部内连接区');
const empty = (outline, label) => area('shared','void',outline,label);

function blockAB(floor) {
  const ground = floor === 1;
  const shared = ground ? [
    link([[539,228],[601,228],[634,258],[684,305],[762,361],[842,393],[927,399],[927,490],
          [862,490],[862,453],[792,453],[792,423],[644,343],[595,302],[539,302]]),
    area('shared','room',[[640,228],[787,228],[808,281],[868,287],[906,332],[887,378],
                        [853,377],[801,344],[757,330],[709,292]],'图书借阅室（图示名称）')
  ] : [
    link(box(217,290,26,159)),
    link([[546,227],[560,228],[620,280],[665,315],[720,351],[771,379],[851,415],
          [870,425],[866,469],[802,468],[802,435],[716,395],[655,357],[586,298],[546,298]]),
    empty([[576,242],[674,240],[695,261],[650,307]],'中庭上空'),
    empty([[691,277],[766,328],[736,357],[668,328]],'中庭上空'),
    empty([[780,332],[870,375],[855,409],[771,373]],'中庭上空'),
    empty([[884,376],[928,392],[928,487],[857,489]],'门庭上空')
  ];
  if (floor >= 2 && floor <= 4) {
    shared.push(
      area('shared','room',[[699,262],[722,229],[785,229],[808,283],[773,323]],'计算机教室'),
      area('shared','room',[[775,329],[814,284],[864,288],[902,334],[879,370]],'计算机教室')
    );
  }
  return [
    ...shared,
    hall('B',68,275,505,23),
    ...rooms('B',[68,118],229,46),
    stair('B','west',2,118,229,29,46),
    ...rooms('B',[147,208,268,330,391,453],229,46),
    toilet('B',453,229,52,47),
    stair('B','east',2,505,230,26,45),
    shaft(space('B','lift',531,252,15,21,'电梯'),'lift',2),
    ...rooms('B',[68,120,169,219],298,45),
    space('B','facility',244,299,25,46,'教师休息室'),
    ...(ground ? [hall('B',218,295,25,50)] : []),
    hall('A',173,446,688,20),
    toilet('A',174,466,54,51),
    stair('A','west',0,228,466,25,51),
    ...rooms('A',[253,304,357,414,457],466,51),
    stair('A','middle',0,457,466,29,51),
    ...rooms('A',[486,547,608,666,725,801],466,51),
    stair('A','east',0,801,465,27,52),
    space('A','facility',828,466,32,51,'教师休息室')
  ];
}

function blockCD(floor) {
  const ground = floor === 1;
  const shared = [
    link([[601,257],[620,257],[627,320],[646,394],[661,473],[677,521],
          [646,530],[632,485],[615,421],[605,365],[598,320]]),
  ];
  if (ground) {
    shared.push(
      area('shared','facility',[[675,264],[766,264],[766,330],[675,335]],'办公室与会议室'),
      area('shared','facility',[[695,466],[786,440],[808,497],[721,535]],'临时卫生所与办公室')
    );
  } else {
    shared.push(link([[270,414],[293,412],[305,476],[281,480]]));
  }
  const annex = floor === 5 ? '用途未标注' : '教室';
  return [
    ...shared,
    hall('D',267,285,351,16),
    hall('D',263,219,33,203),
    space('D','room',206,213,59,40,'教室'),
    ...rooms('D',[232,263],254,36,'facility',ground?'智能中心':'教师办公室'),
    ...[290,313,336,359].map(y=>space('D','facility',232,y,31,23,'教师办公室')),
    space('D','room',207,382,58,39,'教室'),
    stair('D','office-north',3,282,229,16,47),
    stair('D','office-south',3,282,360,18,54),
    stair('D','east',2,571,260,31,25),
    ...rooms('D',[281,328,376,423,472,520,567],301,37),
    toilet('D',567,301,40,37),
    ...(!ground ? [
      space('D',floor===5?'unlabelled':'room',676,262,84,65,annex),
      link([[618,263],[674,263],[676,276],[624,278]]),
    ] : [link(box(617,285,63,14))]),
    hall('C',279,475,367,20),
    ...rooms('C',[303,350,398,447,497,548,595],495,37),
    toilet('C',247,500,47,42),
    stair('C','west',1,244,475,39,25),
    stair('C','east',0,595,495,29,36),
    shaft(space('C','lift',626,513,15,19,'电梯'),'lift'),
    ...(!ground ? [
      area('C',floor===5?'unlabelled':'room',[[691,463],[773,438],[804,495],[725,533]],annex),
      link([[650,480],[690,463],[699,476],[658,496]]),
    ] : [])
  ];
}

const diagonal = [[581,521],[605,478],[646,419],[698,338],[756,258],[782,229],
                  [800,241],[771,274],[716,350],[664,431],[629,488],[604,542]];
const rounded = [[697,433],[710,442],[721,454],[730,470],[734,490],[731,509],[723,529],
                 [708,545],[692,551],[667,554],[650,543],[662,503],[678,451]];

function blockEF(floor) {
  const withF = floor <= 3;
  const curve = floor === 1 ? '体育器材存放库' : floor < 5 ? '多媒体教室' : '用途未标注';
  const areas = [
    hall('E',198,523,405,18),
    ...rooms('E',[237,317,395,474,552],472,52),
    toilet('E',176,473,35,52),
    stair('E','west',2,211,472,25,50),
    stair('E','east',2,552,472,30,51),
    space('E','facility',582,472,24,49,'教师休息室与电气间'),
    area('E',floor===5?'unlabelled':'room',rounded,curve),
    area('E','hall',[[581,529],[617,466],[646,417],[675,430],[647,486],[623,537],[600,552]],'转角走廊'),
  ];
  if (!withF) return areas;
  areas.push(
    link(diagonal),
    shaft(area('F','stair',[[761,219],[791,193],[815,217],[788,243]],'楼梯'),'hall',3),
  );
  if (floor === 1) {
    areas.push(
      area('F','room',[[602,251],[627,222],[660,246],[636,278]],'语音教室'),
      area('F','room',[[632,214],[670,168],[710,204],[677,246]],'语音教室'),
      area('F','room',[[679,249],[710,210],[749,240],[712,279]],'语音教室'),
      area('F','room',[[641,282],[672,250],[706,276],[676,311]],'语音教室'),
      area('F','room',[[741,272],[768,246],[827,309],[800,337]],'语音教室'),
      area('F','room',[[704,322],[733,282],[793,343],[768,384]],'语音教室')
    );
  } else {
    const kind = floor === 2 ? 'room' : 'unlabelled';
    const name = floor === 2 ? '阶梯教室' : '用途未标注';
    areas.push(
      area('F',kind,[[616,252],[686,168],[747,230],[700,307]],name),
      area('F',kind,[[723,345],[772,274],[843,323],[786,392]],name)
    );
  }
  if (floor <= 2) areas.push(area('F','facility',[[626,361],[671,294],[701,320],[655,371]],'卫生间'));
  return areas;
}

export const groups = {
  A: {buildings:['A','B'], draw:blockAB},
  B: {buildings:['C','D'], draw:blockCD},
  C: {buildings:['E','F'], draw:blockEF},
};

export function covers(building, level) {
  return building !== 'F' || level <= 3;
}

export function shaftName(entry) {
  const names={west:'西侧楼梯',east:'东侧楼梯',middle:'中部楼梯',
    'office-north':'办公室北侧楼梯','office-south':'办公室南侧楼梯',hall:'楼梯',lift:'电梯'};
  return names[entry.shaft.slice(2)] || entry.label;
}

export const kinds = {
  hall: {label:'走廊', color:0x91c6b3},
  link: {label:'连接区', color:0x9aafd0},
  room: {label:'教学空间', color:0xe9dfc8},
  unlabelled: {label:'用途未标', color:0xe2e1d9},
  facility: {label:'配套用房', color:0xc1d6e0},
  stair: {label:'楼梯', color:0xd99e57},
  lift: {label:'电梯', color:0x9686bc},
  void: {label:'上空', color:0xacb7ae}
};
