export function decodeBytes(value) {
  const binary = atob(value);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

export function decodeF32(value) {
  return new Float32Array(decodeBytes(value).buffer);
}

export function decodeU16(value) {
  return new Uint16Array(decodeBytes(value).buffer);
}

export function decodePayload(payload) {
  return {
    codes: decodeU16(payload.codes),
    kaAce: decodeF32(payload.cols.kaAce),
    antibodies: [0, 1, 2, 3].map((i) => decodeF32(payload.cols[`ka${i}`])),
    xy: {
      onehot: { x: decodeF32(payload.cols.xOnehot), y: decodeF32(payload.cols.yOnehot) },
      effect: { x: decodeF32(payload.cols.xEffect), y: decodeF32(payload.cols.yEffect) },
    },
  };
}
