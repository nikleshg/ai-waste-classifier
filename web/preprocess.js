// Matches torchvision's Resize((224, 224)) on a PIL image (bilinear with antialiasing),
// then ToTensor and Normalize. Pure functions, tested against Python in tests/.

export const SIZE = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

function coefficients(inSize, outSize) {
  const scale = inSize / outSize;
  const support = Math.max(scale, 1);
  return Array.from({ length: outSize }, (_, i) => {
    const center = (i + 0.5) * scale;
    const start = Math.max(Math.floor(center - support + 0.5), 0);
    const end = Math.min(Math.floor(center + support + 0.5), inSize);
    const weights = [];
    for (let x = start; x < end; x++) {
      weights.push(Math.max(0, 1 - Math.abs((x - center + 0.5) / support)));
    }
    const total = weights.reduce((a, b) => a + b, 0);
    return { start, weights: weights.map((w) => w / total) };
  });
}

function resample(src, width, height, outWidth, outHeight, horizontal) {
  const out = new Uint8ClampedArray(outWidth * outHeight * 4);
  const table = coefficients(horizontal ? width : height, horizontal ? outWidth : outHeight);
  for (let y = 0; y < outHeight; y++) {
    for (let x = 0; x < outWidth; x++) {
      const { start, weights } = table[horizontal ? x : y];
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let k = 0; k < weights.length; k++) {
          const sx = horizontal ? start + k : x;
          const sy = horizontal ? y : start + k;
          sum += src[(sy * width + sx) * 4 + c] * weights[k];
        }
        out[(y * outWidth + x) * 4 + c] = Math.round(sum);
      }
    }
  }
  return out;
}

/** RGBA pixels of any size -> normalized Float32Array in NCHW order. */
export function toTensor(rgba, width, height) {
  const wide = resample(rgba, width, height, SIZE, height, true);
  const small = resample(wide, SIZE, height, SIZE, SIZE, false);
  const data = new Float32Array(3 * SIZE * SIZE);
  for (let i = 0; i < SIZE * SIZE; i++) {
    for (let c = 0; c < 3; c++) {
      data[c * SIZE * SIZE + i] = (small[i * 4 + c] / 255 - MEAN[c]) / STD[c];
    }
  }
  return data;
}

export function softmax(logits) {
  const peak = Math.max(...logits);
  const exp = Array.from(logits, (v) => Math.exp(v - peak));
  const total = exp.reduce((a, b) => a + b, 0);
  return exp.map((v) => v / total);
}
