// Text Style Studio – 피그마 플러그인 (메인 스레드)
// 스튜디오에서 만든 스타일 JSON을 받아 "편집 가능한" 텍스트 레이어로 만듭니다.
// 모든 길이 값은 em 단위(글자 크기 대비)이므로 fontSize를 곱해 px로 변환합니다.

figma.showUI(__html__, { width: 360, height: 520, themeColors: true });

var WEIGHT_WORDS = [
  [100, ['thin', 'hairline']],
  [200, ['extralight', 'ultralight']],
  [300, ['light']],
  [400, ['regular', 'normal', 'book', 'roman']],
  [500, ['medium']],
  [600, ['semibold', 'demibold']],
  [700, ['bold']],
  [800, ['extrabold', 'ultrabold', 'heavy']],
  [900, ['black', 'ultrablack']],
];

function norm(s) {
  return String(s || '').toLowerCase().replace(/[^a-z0-9가-힣]/g, '');
}

function styleWeight(styleName) {
  var n = norm(styleName).replace('italic', '').replace('oblique', '');
  // 긴 단어부터 확인 (extrabold가 bold로 잡히지 않도록)
  var best = null;
  var bestLen = 0;
  for (var i = 0; i < WEIGHT_WORDS.length; i++) {
    var words = WEIGHT_WORDS[i][1];
    for (var j = 0; j < words.length; j++) {
      if (n.indexOf(words[j]) >= 0 && words[j].length > bestLen) {
        best = WEIGHT_WORDS[i][0];
        bestLen = words[j].length;
      }
    }
  }
  var num = n.match(/^(\d{3})/);
  if (num) return parseInt(num[1], 10);
  return best === null ? 400 : best;
}

var fontListCache = null;
async function availableFonts() {
  if (!fontListCache) fontListCache = await figma.listAvailableFontsAsync();
  return fontListCache;
}

async function pickFont(fontSpec, text) {
  var fonts = await availableFonts();
  var weight = fontSpec.weight || 400;
  var italic = !!fontSpec.italic;
  var wanted = [fontSpec.family].concat(fontSpec.candidates || []).filter(Boolean);
  var hasHangul = /[가-힣]/.test(text || '');
  var fallbacks = hasHangul ? ['Pretendard', 'Noto Sans KR', 'Apple SD Gothic Neo', 'Inter'] : ['Inter', 'Roboto'];

  function bestStyleOf(familyFonts) {
    var best = null;
    var bestScore = 1e9;
    for (var i = 0; i < familyFonts.length; i++) {
      var st = familyFonts[i].fontName.style;
      var isItalic = /italic|oblique/i.test(st);
      var score = Math.abs(styleWeight(st) - weight) + (isItalic !== italic ? 1000 : 0);
      if (score < bestScore) {
        bestScore = score;
        best = familyFonts[i].fontName;
      }
    }
    return best;
  }

  function findFamily(name) {
    var key = norm(name);
    if (!key) return [];
    var exact = fonts.filter(function (f) { return norm(f.fontName.family) === key; });
    if (exact.length) return exact;
    // "Black Han Sans Regular" 같은 이름에도 대응
    return fonts.filter(function (f) {
      var fam = norm(f.fontName.family);
      return fam.length > 3 && (key.indexOf(fam) === 0 || fam.indexOf(key) === 0);
    });
  }

  for (var i = 0; i < wanted.length; i++) {
    var fam = findFamily(wanted[i]);
    if (fam.length) return { fontName: bestStyleOf(fam), matched: true };
  }
  for (var k = 0; k < fallbacks.length; k++) {
    var fb = findFamily(fallbacks[k]);
    if (fb.length) return { fontName: bestStyleOf(fb), matched: false };
  }
  return { fontName: { family: 'Inter', style: 'Regular' }, matched: false };
}

function hexToRgb(hex) {
  var h = String(hex || '#000000').replace('#', '');
  if (h.length === 3) h = h.split('').map(function (c) { return c + c; }).join('');
  return {
    r: parseInt(h.substr(0, 2), 16) / 255 || 0,
    g: parseInt(h.substr(2, 2), 16) / 255 || 0,
    b: parseInt(h.substr(4, 2), 16) / 255 || 0,
  };
}

function solidPaint(hex) {
  return { type: 'SOLID', color: hexToRgb(hex) };
}

function fillPaints(fill) {
  if (!fill || fill.type !== 'linear' || !fill.stops || fill.stops.length < 2) {
    return [solidPaint(fill && fill.color ? fill.color : '#000000')];
  }
  // CSS 각도(0 = 아래→위, 90 = 왼→오른) → 피그마 gradientTransform
  var a = ((fill.angle || 0) * Math.PI) / 180;
  var dx = Math.sin(a);
  var dy = -Math.cos(a);
  var transform = [
    [dx, dy, 0.5 - 0.5 * dx - 0.5 * dy],
    [-dy, dx, 0.5 + 0.5 * dy - 0.5 * dx],
  ];
  var stops = fill.stops.map(function (s) {
    var c = hexToRgb(s.color);
    return { position: Math.max(0, Math.min(1, Number(s.pos) || 0)), color: { r: c.r, g: c.g, b: c.b, a: 1 } };
  });
  stops.sort(function (x, y) { return x.position - y.position; });
  return [{ type: 'GRADIENT_LINEAR', gradientTransform: transform, gradientStops: stops }];
}

function shadowEffects(shadows, size, which) {
  var out = [];
  (shadows || []).forEach(function (s) {
    var isInner = s.type === 'inner';
    if ((which === 'inner') !== isInner) return;
    var c = hexToRgb(s.color);
    var base = {
      color: { r: c.r, g: c.g, b: c.b, a: s.opacity === undefined ? 1 : Number(s.opacity) },
      offset: { x: (Number(s.x) || 0) * size, y: (Number(s.y) || 0) * size },
      // 텍스트 레이어는 spread를 지원하지 않아 흐림 반경에 합쳐서 근사
      radius: ((Number(s.blur) || 0) + 2 * (Number(s.spread) || 0)) * size,
      spread: 0,
      visible: true,
      blendMode: 'NORMAL',
    };
    if (isInner) {
      base.type = 'INNER_SHADOW';
    } else {
      base.type = 'DROP_SHADOW';
      base.showShadowBehindNode = false;
    }
    out.push(base);
  });
  return out;
}

function applyTextProps(node, style, fontName, size) {
  node.fontName = fontName;
  node.fontSize = size;
  node.letterSpacing = { value: (Number(style.font && style.font.letterSpacing) || 0) * 100, unit: 'PERCENT' };
  node.lineHeight = { value: 115, unit: 'PERCENT' };
  node.textAutoResize = 'WIDTH_AND_HEIGHT';
}

// 스타일을 텍스트 노드(들)에 입힘. 외곽선이 2겹 이상이면 뒤에 레이어를 추가로 깔아 그룹으로 묶음.
async function styleTextNode(top, style, fontName) {
  var size = top.fontSize;
  var strokes = (style.strokes || []).filter(function (s) { return Number(s.width) > 0; });
  var outerFx = shadowEffects(style.shadows, size, 'outer');
  var innerFx = shadowEffects(style.shadows, size, 'inner');

  top.fills = fillPaints(style.fill);
  top.strokes = [];
  top.effects = [];

  if (strokes.length <= 1) {
    if (strokes.length === 1) {
      top.strokes = [solidPaint(strokes[0].color)];
      top.strokeWeight = strokes[0].width * size;
      top.strokeAlign = 'OUTSIDE';
      top.strokeJoin = 'ROUND';
    }
    top.effects = outerFx.concat(innerFx);
    top.name = top.characters.slice(0, 30);
    return top;
  }

  // 여러 겹 외곽선: 바깥 외곽선부터 아래에 깔림
  var parent = top.parent;
  var index = parent.children.indexOf(top);
  var layers = [];
  var cum = 0;
  strokes.forEach(function (s) { cum += Number(s.width); });
  for (var i = strokes.length - 1; i >= 1; i--) {
    var under = top.clone();
    under.fills = [solidPaint(strokes[i].color)];
    under.strokes = [solidPaint(strokes[i].color)];
    under.strokeWeight = cum * size;
    under.strokeAlign = 'OUTSIDE';
    under.strokeJoin = 'ROUND';
    under.effects = i === strokes.length - 1 ? outerFx : [];
    under.name = '외곽선 ' + (i + 1);
    under.locked = true; // 글자 편집은 맨 위 레이어에서 (플러그인 '글자 맞추기'로 동기화)
    layers.push(under);
    cum -= Number(strokes[i].width);
  }
  top.strokes = [solidPaint(strokes[0].color)];
  top.strokeWeight = strokes[0].width * size;
  top.strokeAlign = 'OUTSIDE';
  top.strokeJoin = 'ROUND';
  top.effects = innerFx;
  top.name = '글자 (여기서 편집)';
  layers.push(top);

  var group = figma.group(layers, parent, index);
  // clone()은 원본 '위'에 생기므로, 바깥 외곽선 → 안쪽 → 글자 순서로 다시 쌓음 (appendChild = 맨 위로)
  for (var k = 0; k < layers.length; k++) group.appendChild(layers[k]);
  group.name = '스타일 텍스트 · ' + top.characters.slice(0, 20);
  group.setPluginData('tss-style', JSON.stringify(style));
  return group;
}

async function createStyled(style) {
  var size = Number(style.fontSize) || 120;
  var text = style.text || 'Text';
  var picked = await pickFont(style.font || {}, text);
  await figma.loadFontAsync(picked.fontName);

  var node = figma.createText();
  applyTextProps(node, style, picked.fontName, size);
  node.characters = text;
  node.setPluginData('tss-style', JSON.stringify(style));

  var vp = figma.viewport.center;
  var styled;

  if (style.background) {
    var frame = figma.createFrame();
    frame.name = '레퍼런스 스타일 텍스트';
    frame.fills = [solidPaint(style.background)];
    frame.clipsContent = false;
    frame.appendChild(node);
    styled = await styleTextNode(node, style, picked.fontName);
    var strokeTotal = 0;
    (style.strokes || []).forEach(function (s) { strokeTotal += Number(s.width) || 0; });
    var pad = Math.round(size * (0.3 + strokeTotal));
    styled.x = pad;
    styled.y = pad;
    frame.resize(Math.max(1, Math.round(styled.width + pad * 2)), Math.max(1, Math.round(styled.height + pad * 2)));
    frame.x = Math.round(vp.x - frame.width / 2);
    frame.y = Math.round(vp.y - frame.height / 2);
    figma.currentPage.appendChild(frame);
    figma.currentPage.selection = [frame];
    figma.viewport.scrollAndZoomIntoView([frame]);
  } else {
    figma.currentPage.appendChild(node);
    styled = await styleTextNode(node, style, picked.fontName);
    styled.x = Math.round(vp.x - styled.width / 2);
    styled.y = Math.round(vp.y - styled.height / 2);
    figma.currentPage.selection = [styled];
    figma.viewport.scrollAndZoomIntoView([styled]);
  }
  return picked;
}

async function applyToSelection(style) {
  var targets = figma.currentPage.selection.filter(function (n) { return n.type === 'TEXT'; });
  if (!targets.length) throw new Error('텍스트 레이어를 먼저 선택해 주세요.');
  var keepFont = !!style.keepFont;
  for (var i = 0; i < targets.length; i++) {
    var t = targets[i];
    if (t.hasMissingFont) throw new Error('선택한 텍스트에 없는 서체가 있어요: ' + t.name);
    var fontName;
    if (keepFont && t.fontName !== figma.mixed) {
      fontName = t.fontName;
    } else {
      var picked = await pickFont(style.font || {}, t.characters);
      fontName = picked.fontName;
    }
    await figma.loadFontAsync(fontName);
    t.fontName = fontName;
    if (!keepFont) {
      t.letterSpacing = { value: (Number(style.font && style.font.letterSpacing) || 0) * 100, unit: 'PERCENT' };
    }
    t.setPluginData('tss-style', JSON.stringify(style));
    await styleTextNode(t, style, fontName);
  }
  return targets.length;
}

// 여러 겹 외곽선 그룹에서 맨 위 글자를 기준으로 아래 레이어 글자를 맞춤
async function syncGroups() {
  var count = 0;
  var sel = figma.currentPage.selection;
  for (var i = 0; i < sel.length; i++) {
    var g = sel[i];
    if (g.type !== 'GROUP') continue;
    var texts = g.children.filter(function (n) { return n.type === 'TEXT'; });
    if (texts.length < 2) continue;
    // 편집용 레이어 = 잠기지 않은 레이어 (없으면 맨 위)
    var top = texts.filter(function (n) { return !n.locked; })[0] || texts[texts.length - 1];
    for (var j = 0; j < texts.length; j++) {
      var t = texts[j];
      if (t === top) continue;
      var fn = top.fontName === figma.mixed ? t.fontName : top.fontName;
      if (fn !== figma.mixed) await figma.loadFontAsync(fn);
      if (t.fontName !== figma.mixed) await figma.loadFontAsync(t.fontName);
      t.locked = false;
      t.fontName = fn;
      t.fontSize = top.fontSize;
      t.letterSpacing = top.letterSpacing;
      t.lineHeight = top.lineHeight;
      t.characters = top.characters;
      t.x = top.x;
      t.y = top.y;
      t.locked = true;
    }
    g.name = '스타일 텍스트 · ' + top.characters.slice(0, 20);
    count++;
  }
  if (!count) throw new Error('외곽선이 여러 겹인 "스타일 텍스트" 그룹을 선택해 주세요.');
  return count;
}

figma.ui.onmessage = async function (msg) {
  try {
    if (msg.type === 'create') {
      var picked = await createStyled(msg.style);
      var f = picked.fontName.family + ' ' + picked.fontName.style;
      figma.ui.postMessage({
        type: 'done',
        text: picked.matched ? '만들었어요 · 서체: ' + f : '"' + ((msg.style.font || {}).family || '') + '" 서체가 피그마에 없어 ' + f + '(으)로 대신 적용했어요. 서체를 설치하면 바꿀 수 있어요.',
        warn: !picked.matched,
      });
    } else if (msg.type === 'apply') {
      var n = await applyToSelection(msg.style);
      figma.ui.postMessage({ type: 'done', text: '선택한 텍스트 ' + n + '개에 스타일을 적용했어요.' });
    } else if (msg.type === 'sync') {
      var c = await syncGroups();
      figma.ui.postMessage({ type: 'done', text: '그룹 ' + c + '개의 글자를 맞췄어요.' });
    } else if (msg.type === 'resize') {
      figma.ui.resize(360, msg.height);
    }
  } catch (e) {
    figma.ui.postMessage({ type: 'error', text: String(e && e.message ? e.message : e) });
  }
};
