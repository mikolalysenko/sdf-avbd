// The immutable part of each body is shared by the solver and the renderer.
// Repeated instances often have identical shape, material AND mass properties.
// Compare the packed words, including flags, instead of relying on shape ids.
const WORDS = 48;

export function packBodyStatics(data) {
  const src = new Uint32Array(data);
  const count = src.length / WORDS;
  const direct = { data, layout: null };
  if (count < 256) return direct;

  const index = new Uint32Array((count + 3) & ~3);
  const records = [];
  const buckets = new Map();
  const runs = [];
  function same(a, b) {
    for (let k = 0; k < WORDS; ++k) if (src[a + k] !== src[b + k]) return false;
    return true;
  }
  for (let i = 0; i < count; ++i) {
    const start = i * WORDS;
    if (i && same(start, start - WORDS)) {
      index[i] = index[i - 1];
      continue;
    }
    let hash = 2166136261;
    for (let k = 0; k < WORDS; ++k) hash = Math.imul(hash ^ src[start + k], 16777619);
    let bucket = buckets.get(hash);
    if (!bucket) buckets.set(hash, bucket = []);
    let id = bucket.find(j => same(start, records[j]));
    if (id === undefined) {
      id = records.length;
      records.push(start);
      bucket.push(id);
      // A small saving doesn't pay for dependent loads in every pass.
      if (records.length > count / 2) return direct;
    }
    index[i] = id;
    if (runs.length <= 8) runs.push([i, id]);
  }
  // A few homogeneous runs need only inline interval tests. Interleaved
  // instances use a 16-byte aligned index prefix in the same binding.
  const prefix = runs.length > 8 ? index.length : 0;
  const packed = new Uint32Array(prefix + WORDS * records.length);
  if (prefix) packed.set(index);
  records.forEach((offset, id) => packed.set(src.subarray(offset, offset + WORDS), prefix + WORDS * id));
  return { data: packed, layout: { prefix, runs: prefix ? [] : runs } };
}

export function bodyStaticWgsl(declaration, layout) {
  let access = 'body_static[bi]';
  let type = 'array<BodyStatic>';
  let header = '';
  if (layout?.prefix) {
    type = 'BodyTable';
    header = `struct BodyTable { index: array<u32, ${layout.prefix}>, records: array<BodyStatic>, }\n`;
    access = 'body_static.records[body_static.index[bi]]';
  } else if (layout) {
    let id = '0u';
    for (const [start, record] of layout.runs.slice(1)) {
      id = `select(${id}, ${record}u, bi >= ${start}u)`;
    }
    access = `body_static[${id}]`;
  }
  return `${header}${declaration}: ${type};
fn body_props(bi: u32) -> BodyStatic { return ${access}; }`;
}
