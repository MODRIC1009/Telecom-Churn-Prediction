import { geoEquirectangular, geoPath, geoGraticule10 } from "d3-geo";
import type { Code } from "./catalog";

// Ray/sphere intersection in orthographic camera space, with a generated geographic texture.
export function renderer(
  canvas: HTMLCanvasElement,
  countries: GeoJSON.FeatureCollection,
  ids: Record<number, Code>,
) {
  const gl = canvas.getContext("webgl2", {
    alpha: true,
    antialias: true,
    preserveDrawingBuffer: true,
  });
  if (!gl) return;
  function shader(type: number, src: string) {
    const s = gl!.createShader(type)!;
    gl!.shaderSource(s, src);
    gl!.compileShader(s);
    if (!gl!.getShaderParameter(s, gl!.COMPILE_STATUS))
      throw new Error(gl!.getShaderInfoLog(s) || "Shader");
    return s;
  }
  const program = gl.createProgram()!;
  const vertex = shader(
    gl.VERTEX_SHADER,
    `#version 300 es
void main(){gl_Position=vec4(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.,0.,1.);}`,
  );
  const fragment = shader(
    gl.FRAGMENT_SHADER,
    `#version 300 es
precision highp float;
uniform vec2 viewport,rotation;
uniform float radius;
uniform sampler2D earth;
out vec4 color;
void main(){
vec2 uv=(gl_FragCoord.xy-.5*viewport)/radius;
float len=length(uv);
if(len>1.){color=vec4(.04,.48,.89,.45*exp(-32.*(len-1.)));return;}
vec3 N=vec3(uv,sqrt(max(0.,1.-dot(uv,uv))));
float c=cos(rotation.y),s=sin(rotation.y);
vec3 p=vec3(N.x,N.y*c+N.z*s,N.z*c-N.y*s);
float x=fract(.5+(atan(p.x,p.z)+rotation.x)/6.2831853);
float y=.5-asin(clamp(p.y,-1.,1.))/3.14159265;
vec3 ink=texture(earth,vec2(x,y)).rgb;
float sun=max(.0,dot(N,normalize(vec3(-.5,.5,1.))));
color=vec4(ink*(.55+.63*sun)+vec3(.04,.41,.73)*pow(1.-N.z,3.),1.);
}`,
  );
  gl.attachShader(program, vertex);
  gl.attachShader(program, fragment);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error("Link");
  gl.useProgram(program);
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const sheet = document.createElement("canvas");
  sheet.width = Math.min(4096, gl.getParameter(gl.MAX_TEXTURE_SIZE));
  sheet.height = sheet.width / 2;
  const ctx = sheet.getContext("2d")!;
  const path = geoPath(
    geoEquirectangular()
      .scale(sheet.width / (2 * Math.PI))
      .translate([sheet.width / 2, sheet.height / 2]),
    ctx,
  );
  let previous = "";
  return {
    paint(
      code: Code,
      angle: number[],
      r: number,
      colors: Record<string, string>,
    ) {
      const key = code + JSON.stringify(colors);
      if (previous !== key) {
        ctx.fillStyle = "#0c2649";
        ctx.fillRect(0, 0, sheet.width, sheet.height);
        for (const f of countries.features) {
          const c = ids[Number(f.id)];
          ctx.beginPath();
          path(f);
          ctx.fillStyle = colors[c] || "#21507a";
          ctx.fill();
          ctx.strokeStyle = c === code ? "#ffffff" : c ? "#93fee7" : "#457195";
          ctx.lineWidth = c === code ? 1.6 : 0.65;
          ctx.stroke();
        }
        ctx.beginPath();
        path(geoGraticule10());
        ctx.strokeStyle = "#b7e7ff38";
        ctx.lineWidth = 1;
        ctx.stroke();
        gl.texImage2D(
          gl.TEXTURE_2D,
          0,
          gl.RGBA,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          sheet,
        );
        previous = key;
      }
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.uniform2f(
        gl.getUniformLocation(program, "viewport"),
        canvas.width,
        canvas.height,
      );
      gl.uniform2f(
        gl.getUniformLocation(program, "rotation"),
        (angle[0] * Math.PI) / 180,
        (angle[1] * Math.PI) / 180,
      );
      gl.uniform1f(gl.getUniformLocation(program, "radius"), r);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
    dispose() {
      gl.deleteTexture(tex);
      gl.deleteShader(vertex);
      gl.deleteShader(fragment);
      gl.deleteProgram(program);
    },
  };
}
