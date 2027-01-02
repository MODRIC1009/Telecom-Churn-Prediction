import { useEffect, useRef, useState } from "react";
import * as T from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { geoEquirectangular, geoPath, geoGraticule10 } from "d3-geo";
import { feature } from "topojson-client";
import world from "world-atlas/countries-110m.json";
import { codes, Code } from "../lib/catalog";
import { Country, useT } from "./common";
import { random } from "../lib/research6";
const cities: Record<Code, [number, number]> = {
  ARE: [55.27, 25.2],
  SAU: [46.71, 24.71],
  KWT: [47.98, 29.37],
  OMN: [58.43, 23.58],
  QAT: [51.53, 25.28],
  BHR: [50.58, 26.22],
};
function vector([lon, lat]: number[], r = 1) {
  const a = (lon * Math.PI) / 180,
    b = (lat * Math.PI) / 180;
  return new T.Vector3(
    r * Math.cos(b) * Math.cos(a),
    r * Math.sin(b),
    -r * Math.cos(b) * Math.sin(a),
  );
}
function surface() {
  const el = document.createElement("canvas");
  el.width = 2048;
  el.height = 1024;
  const ctx = el.getContext("2d")!,
    path = geoPath(
      geoEquirectangular()
        .scale(2048 / Math.PI / 2)
        .translate([1024, 512]),
      ctx,
    );
  ctx.fillStyle = "#031b39";
  ctx.fillRect(0, 0, 2048, 1024);
  const map = feature(
    world as any,
    world.objects.countries as any,
  ) as unknown as GeoJSON.FeatureCollection;
  for (const f of map.features) {
    ctx.beginPath();
    path(f);
    ctx.fillStyle = [682, 784, 414, 512, 48, 634].includes(Number(f.id))
      ? "#16baae"
      : "#1c537e";
    ctx.fill();
    ctx.strokeStyle = "#589fbd";
    ctx.lineWidth = 0.65;
    ctx.stroke();
  }
  ctx.beginPath();
  path(geoGraticule10());
  ctx.strokeStyle = "#9acfff35";
  ctx.stroke();
  return new T.CanvasTexture(el);
}
const vs =
  "varying vec2 v; varying vec3 n;void main(){v=uv;n=normal;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}";
const fs = `uniform sampler2D surface;uniform float time;uniform float hour;uniform float clouds;varying vec3 n;varying vec2 v;
float hash(vec3 p){p=fract(p*.1031);p+=dot(p,p.yzx+33.33);return fract((p.x+p.y)*p.z);}
float noise(vec3 x){vec3 p=floor(x),a=fract(x);a=a*a*(3.-2.*a);
return mix(mix(mix(hash(p),hash(p+vec3(1,0,0)),a.x),mix(hash(p+vec3(0,1,0)),hash(p+vec3(1,1,0)),a.x),a.y),
mix(mix(hash(p+vec3(0,0,1)),hash(p+vec3(1,0,1)),a.x),mix(hash(p+vec3(0,1,1)),hash(p+vec3(1,1,1)),a.x),a.y),a.z);}
void main(){
vec3 p=normalize(n),s=normalize(vec3(cos(hour),.26,-sin(hour)));
float light=smoothstep(-.26,.65,dot(p,s));
vec3 c=texture2D(surface,v).rgb*(.42+.68*light);
vec3 q=p*6.+vec3(time*.015,0.,0.);
float a=0.;for(int i=0;i<4;i++){a+=max(0.,.6*noise(q)+.28*noise(q*3.)+.12*noise(q*9.)-.56);q+=s*.08;}
float rim=pow(1.-clamp(dot(normalize(cameraPosition-p),p),0.,1.),3.);
gl_FragColor=vec4(c+clouds*min(a,.65)*vec3(.36,.48,.55)*(.24+.76*light)+rim*vec3(.16,.57,.88),1.);
}`;
export default function Globe({
  code,
  pick,
}: {
  code: Code;
  pick: (c: Code) => void;
}) {
  const t = useT(),
    host = useRef<HTMLDivElement>(null),
    [low, quality] = useState(false),
    [paused, pause] = useState(
      matchMedia("(prefers-reduced-motion: reduce)").matches,
    ),
    [hour, set] = useState(8),
    [zoom, focus] = useState(false),
    [failed, fail] = useState(false),
    [routes, toggle] = useState(true);
  const config = useRef({ code, paused, hour, zoom, low, routes });
  config.current = { code, paused, hour, zoom, low, routes };
  useEffect(() => {
    const root = host.current!;
    let renderer: T.WebGLRenderer;
    try {
      renderer = new T.WebGLRenderer({ alpha: true, antialias: true });
    } catch {
      fail(true);
      return;
    }
    root.appendChild(renderer.domElement);
    const scene = new T.Scene(),
      camera = new T.PerspectiveCamera(42, 1, 0.01, 50);
    camera.position.copy(vector([28, 14], 3.6));
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enablePan = false;
    controls.minDistance = 1.16;
    controls.maxDistance = 6;
    const texture = surface(),
      uniforms = {
        surface: { value: texture },
        hour: { value: 1 },
        time: { value: 0 },
        clouds: { value: 1 },
      };
    const planet = new T.Mesh(
      new T.SphereGeometry(1, 112, 80),
      new T.ShaderMaterial({ vertexShader: vs, fragmentShader: fs, uniforms }),
    );
    scene.add(planet);
    const randomize = random(72);
    const stars = Array.from({ length: 1900 }, () =>
      new T.Vector3(randomize() - 0.5, randomize() - 0.5, randomize() - 0.5)
        .normalize()
        .multiplyScalar(14),
    );
    scene.add(
      new T.Points(
        new T.BufferGeometry().setFromPoints(stars),
        new T.PointsMaterial({ color: 0x9fbfe9, size: 0.017 }),
      ),
    );
    const paths = new T.Group();
    scene.add(paths);
    function bead(r: number, color: number) {
      return new T.Mesh(
        new T.SphereGeometry(r, 12, 10),
        new T.MeshBasicMaterial({ color }),
      );
    }
    const markers = codes.map((c) => {
      const b = bead(0.009, 0xffffff);
      b.position.copy(vector(cities[c], 1.006));
      scene.add(b);
      return b;
    });
    const routes7 = [
      [
        [48, 29.4],
        [51, 26.2],
        [55, 26.5],
        [56.8, 26.1],
        [58.4, 23.6],
        [72.8, 19],
      ],
      [
        [55.3, 25.2],
        [56.3, 26.6],
        [58.8, 23.5],
        [54, 16.8],
        [44, 12],
        [38, 21],
        [32.5, 30],
      ],
      [
        [58.43, 23.58],
        [64, 11],
        [79, 5],
        [94, 5],
        [103.8, 1.35],
      ],
      [
        [50.6, 26.2],
        [51.5, 25.3],
        [54.4, 24.5],
      ],
    ];
    const flows = routes7.map((r, i) => {
      const curve = new T.CatmullRomCurve3(r.map((p) => vector(p, 1.01)));
      const pts = curve
        .getPoints(180)
        .map((p) => p.normalize().multiplyScalar(1.008));
      paths.add(
        new T.Line(
          new T.BufferGeometry().setFromPoints(pts),
          new T.LineBasicMaterial({ color: i % 2 ? 0xffbe62 : 0x42ffdb }),
        ),
      );
      const dot = bead(0.009, 0xffed96);
      paths.add(dot);
      return { dot, curve };
    });
    const satellites = [0.35, 1.2, 2.3].map((angle, i) => {
      const orbit = new T.Group();
      orbit.rotation.z = angle;
      orbit.rotation.y = i;
      const r = 1.17 + i * 0.055,
        ring = Array.from({ length: 144 }, (_, j) => vector([j * 2.5, 0], r));
      orbit.add(
        new T.LineLoop(
          new T.BufferGeometry().setFromPoints(ring),
          new T.LineBasicMaterial({
            color: 0x8ecaff,
            transparent: true,
            opacity: 0.22,
          }),
        ),
      );
      const sat = bead(0.014, 0x9cf3ff);
      orbit.add(sat);
      paths.add(orbit);
      return { sat, r };
    });
    let target = "",
      fly = true,
      last = 0,
      elapsed = 0,
      frame = 0,
      dpr = 0;
    const resize = new ResizeObserver(() => {
      camera.aspect = root.clientWidth / root.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(root.clientWidth, root.clientHeight);
      target = "";
    });
    resize.observe(root);
    controls.addEventListener("start", () => {
      fly = false;
    });
    function render(ms: number) {
      frame = requestAnimationFrame(render);
      const s = config.current,
        delta = ms - last;
      if (delta < (s.paused ? 100 : s.low ? 48 : 25) || document.hidden) return;
      last = ms;
      if (!s.paused) elapsed += Math.min(80, delta) / 1000;
      const ratio = s.low ? 1 : Math.min(devicePixelRatio, 1.6);
      if (ratio !== dpr) {
        renderer.setPixelRatio(ratio);
        dpr = ratio;
      }
      const key = s.code + String(s.zoom);
      if (target !== key) {
        target = key;
        fly = true;
      }
      if (fly) {
        const end = vector(
          cities[s.code],
          s.zoom ? 1.29 : Math.max(3.48, 3.15 / camera.aspect),
        );
        camera.position.lerp(end, s.paused ? 1 : 0.085);
        if (camera.position.distanceTo(end) < 0.003) fly = false;
      }
      controls.update();
      uniforms.hour.value = ((12 - s.hour) * Math.PI) / 12;
      uniforms.time.value = elapsed;
      uniforms.clouds.value = s.low ? 0 : 1;
      markers.forEach((m, i) => {
        m.scale.setScalar(codes[i] === s.code ? 1.55 : 0.55);
        m.material.color.setHex(codes[i] === s.code ? 0xffbe62 : 0xffffff);
      });
      flows.forEach(({ dot, curve }, i) =>
        dot.position.copy(
          curve
            .getPoint((elapsed * 0.065 + i * 0.28) % 1)
            .normalize()
            .multiplyScalar(1.012),
        ),
      );
      satellites.forEach(({ sat, r }, i) =>
        sat.position.copy(vector([elapsed * (11 + i) + i * 117, 0], r)),
      );
      paths.visible = s.routes;
      renderer.render(scene, camera);
    }
    render(100);
    return () => {
      cancelAnimationFrame(frame);
      resize.disconnect();
      controls.dispose();
      texture.dispose();
      scene.traverse((o) => {
        if (
          o instanceof T.Mesh ||
          o instanceof T.Line ||
          o instanceof T.Points
        ) {
          o.geometry.dispose();
          o.material.dispose();
        }
      });
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
    };
  }, []);
  return (
    <div className="orb7">
      <div ref={host} className="sky7">
        {failed && (
          <a href="#atlas">{t("Open canvas atlas", "أطلس ثنائي الأبعاد")}</a>
        )}
      </div>
      <div className="hud7">
        <b>GULFSIGNAL / {code}</b>
        <span>
          {t("Orbital simulation", "محاكاة مدارية")} · {hour}:00 UTC
        </span>
      </div>
      <div className="console7">
        <Country code={code} onChange={pick} />
        <a href={"#universe?market=" + code}>
          {t("Network universe", "عالم الشبكات")} ↗
        </a>
        <button
          aria-label="Fullscreen"
          onClick={() =>
            document.fullscreenElement
              ? document.exitFullscreen()
              : host.current?.parentElement?.requestFullscreen?.()
          }
        >
          ⛶
        </button>
        <button onClick={() => focus(!zoom)}>
          {zoom ? t("Earth", "الأرض") : t("Approach", "اقتراب")}
        </button>
        <button onClick={() => pause(!paused)}>
          {paused ? t("Play", "تشغيل") : t("Pause", "توقف")}
        </button>
        <button aria-pressed={routes} onClick={() => toggle(!routes)}>
          {t("Links", "الروابط")}
        </button>
        <button aria-pressed={low} onClick={() => quality(!low)}>
          {t("Eco", "اقتصادي")}
        </button>
        <input
          type="range"
          aria-label="UTC"
          min={0}
          max={23}
          value={hour}
          onChange={(e) => set(+e.target.value)}
        />
        <a href={"#terrain?market=" + code}>{t("Enter city", "المدينة")} ↗</a>
      </div>
      <small>
        {t(
          "Drag to orbit. Simulated clouds, satellites and schematic subsea paths illustrate connectivity. Positions and traffic are fictional.",
          "اسحب للتدوير. السحب والأقمار ومسارات الربط وحركة البيانات افتراضية.",
        )}
      </small>
    </div>
  );
}
