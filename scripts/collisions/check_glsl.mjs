// Runs in the check page. Only these synthetic vertices use WebGL, completely
// independent of the simulation and its WebGPU buffers.
export async function checkGLSL() {
  const $ = s => document.querySelector('#solver ' + s);
  const source = $('.source').textContent;
  const file = await fetch($('a[download]').href);
  if (!file.ok || (await file.text()).trim() !== source) throw Error('GLSL download differs from listing');
  let copied;
  Object.defineProperty(navigator, 'clipboard', {
    configurable: true, value: { writeText: async text => { copied = text; } },
  });
  try {
    $('.copy').click();
    if (copied !== source) throw Error('Copy GLSL differs from listing');
  } finally {
    delete navigator.clipboard;
  }

  const gl = document.createElement('canvas').getContext('webgl2');
  if (!gl) throw Error('The GLSL check needs WebGL 2');
  const program = gl.createProgram();
  function stage(kind, body) {
    const shader = gl.createShader(kind);
    gl.shaderSource(shader, '#version 300 es\nprecision highp float;\n' + body);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
  }
  stage(gl.VERTEX_SHADER, `
    uniform vec3 oldForce, error;
    uniform float friction;
    out vec3 force;
    ${source}
    void main() {
      force = contact(oldForce, error, vec3(10., 4., 4.), friction);
      gl_Position = vec4(0., 0., 0., 1.);
    }`);
  stage(gl.FRAGMENT_SHADER, 'out vec4 color; void main() { color = vec4(0.); }');
  gl.transformFeedbackVaryings(program, ['force'], gl.INTERLEAVED_ATTRIBS);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  gl.enable(gl.RASTERIZER_DISCARD);
  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.TRANSFORM_FEEDBACK_BUFFER, buffer);
  gl.bufferData(gl.TRANSFORM_FEEDBACK_BUFFER, 12, gl.STREAM_READ);
  gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, buffer);
  const loc = key => gl.getUniformLocation(program, key);
  function check(name, F, C, mu, expected) {
    gl.uniform3fv(loc('oldForce'), F);
    gl.uniform3fv(loc('error'), C);
    gl.uniform1f(loc('friction'), mu);
    gl.beginTransformFeedback(gl.POINTS);
    gl.drawArrays(gl.POINTS, 0, 1);
    gl.endTransformFeedback();
    const out = new Float32Array(3);
    gl.getBufferSubData(gl.TRANSFORM_FEEDBACK_BUFFER, 0, out);
    if (gl.getError() || !out.every((v, i) => Math.abs(v - expected[i]) < 1e-5)) {
      throw Error(`${name}: GLSL returned ${out}, expected ${expected}`);
    }
  }
  const numbers = s => $(s).textContent.replaceAll('−', '-').match(/-?\d+\.?\d*/g).map(Number);
  for (const b of document.querySelectorAll('#solver .cases button')) {
    b.click();
    check(b.textContent, [2, 0, 0], numbers('.input'), numbers('.mu')[0], numbers('.answer'));
  }
  const zero = [0, 0, 0];
  check('zero slip', [3, 0, 0], zero, .5, [3, 0, 0]);
  check('zero load', [5, 3, 4], [.5, 0, 0], 1, zero);
  check('frictionless', zero, [-.2, 1, 0], 0, [2, 0, 0]);
  check('on the circle', [5, 3, 4], zero, 1, [5, 3, 4]);
  check('carried tangent', [2, 1, -1], [0, -.5, .75], .5, [2, .6, -.8]);
  return source;
}
