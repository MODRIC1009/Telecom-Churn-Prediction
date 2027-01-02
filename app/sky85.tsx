import { useEffect, useRef } from "react";
import * as T from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { Scenario, Snapshot85, shade85 } from "../lib/universe85";
import { random } from "../lib/research6";

type Frame = {
  data: Snapshot85;
  s: Scenario;
  layer: number;
  capacity: number;

  fail: () => void;
};
export default function Sky85(props: Frame) {
  const host = useRef<HTMLDivElement>(null),
    refresh = useRef<(a: Frame) => void>(() => {});
  useEffect(() => {
    const el = host.current!;
    let gl: T.WebGLRenderer;
    try {
      gl = new T.WebGLRenderer({ antialias: true });
    } catch {
      props.fail();
      return;
    }
    gl.setPixelRatio(Math.min(devicePixelRatio, 1.5));
    gl.setClearColor(0x07192e);
    el.append(gl.domElement);
    gl.domElement.addEventListener("webglcontextlost", props.fail);
    const scene = new T.Scene(),
      cam = new T.PerspectiveCamera(37, 1, 0.1, 140);
    cam.position.set(14, 29, 31);
    const controls = new OrbitControls(cam, gl.domElement);
    controls.enablePan = false;
    controls.maxPolarAngle = 1.34;
    controls.minDistance = 10;
    controls.maxDistance = 65;
    const sun = new T.DirectionalLight(0xfff1ce, 2.5);
    sun.position.set(9, 24, 12);
    scene.add(sun, new T.HemisphereLight(0xc4efff, 0x5887ac, 1.9));
    const box = new T.BoxGeometry(),
      lit = new T.MeshStandardMaterial({ roughness: 0.78 }),
      flat = new T.MeshBasicMaterial();
    const base = new T.InstancedMesh(box, lit, 576),
      city = new T.InstancedMesh(box, lit, 576 * 5),
      masts = new T.InstancedMesh(box, flat, 120);
    for (const obj of [base, city, masts]) {
      scene.add(obj);
      obj.frustumCulled = false;
    }
    const lineGeo = new T.BufferGeometry(),
      wire = new T.LineSegments(
        lineGeo,
        new T.LineBasicMaterial({
          color: 0x9dbaec,
          transparent: true,
          opacity: 0.67,
        }),
      );
    scene.add(wire);
    wire.frustumCulled = false;
    const sat = new T.Mesh(box, new T.MeshBasicMaterial({ color: 0xc9bcff }));
    sat.scale.set(1.6, 0.24, 0.6);
    sat.position.set(-7, 7, -5);
    scene.add(sat);
    const dummy = new T.Object3D(),
      color = new T.Color();
    function place(
      mesh: T.InstancedMesh,
      i: number,
      x: number,
      y: number,
      z: number,
      w: number,
      h: number,
      d: number,
      c: string,
      rot = 0,
    ) {
      dummy.position.set(x, y + h / 2, z);
      dummy.scale.set(w, h, d);
      dummy.rotation.y = rot;
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
      mesh.setColorAt(i, color.set(c));
    }
    const draw = () => gl.render(scene, cam);
    const resize = new ResizeObserver(() => {
      let w = el.clientWidth,
        h = el.clientHeight;
      if (!w || !h) return;
      gl.setSize(w, h, false);
      cam.aspect = w / h;
      cam.fov = w < h ? 59 : 37;
      cam.updateProjectionMatrix();
      draw();
    });
    resize.observe(el);
    controls.addEventListener("change", draw);
    const lines = new Float32Array(12 * 6);
    lineGeo.setAttribute("position", new T.BufferAttribute(lines, 3));
    refresh.current = ({ data, s, layer, capacity }) => {
      const rng = random(s.seed),
        hist = s.month < 0;
      let b = 0,
        m = 0,
        l = 0;
      const top = (h: number) => 0.23 + Math.max(0, h) / 350;
      data.cells.forEach((p, i) => {
        const x = p.x - 11.5,
          z = p.y - 11.5,
          y = top(p.h),
          pop = s.month === -2 ? p.old : p.pop;
        place(base, i, x, 0, z, 0.965, y, 0.965, shade85(p, s.month, layer));
        for (let k = 0; k < 5; k++) {
          const u = rng(),
            v = rng(),
            r = rng();
          if ((!s.clutter && !hist) || pop < 100 || k > Math.log10(pop) - 1)
            continue;
          const h =
            0.08 + Math.min(3.4, Math.sqrt(pop) * 0.012) * (0.24 + 0.76 * r);
          place(
            city,
            b++,
            x + (u - 0.5) * 0.7,
            y,
            z + (v - 0.5) * 0.7,
            0.12 + 0.11 * v,
            h,
            0.12 + 0.11 * u,
            r > 0.84 ? "#bfe9ef" : "#5997b4",
          );
        }
      });
      sat.visible = !hist && !!s.backup;
      if (!hist)
        for (const st of data.towers) {
          const x = st.x - 11.5,
            z = st.y - 11.5,
            y = top(data.cells[24 * st.y + st.x].h);
          const c = !st.active
            ? "#ff375b"
            : st.used >= capacity
              ? "#ffb640"
              : "#53ffe0";
          place(masts, m++, x, y, z, 0.105, 2.95, 0.105, "#effaff");
          place(masts, m++, x, y + 2.95, z, 0.38, 0.4, 0.38, c);
          for (let j = 0; j < 3; j++) {
            const a = ((s.bearing + j * 120) * Math.PI) / 180;
            place(
              masts,
              m++,
              x + 0.58 * Math.sin(a),
              y + 2.87,
              z - 0.58 * Math.cos(a),
              0.11,
              0.09,
              1.08,
              c,
              -a,
            );
          }
          if (sat.visible && st.active) {
            lines.set([-7, 7, -5, x, y + 3, z], l);
            l += 6;
          }
        }
      lineGeo.setDrawRange(0, l / 3);
      lineGeo.attributes.position.needsUpdate = true;
      masts.count = m;
      city.count = b;
      for (const obj of [base, city, masts]) {
        obj.instanceMatrix.needsUpdate = true;
        if (obj.instanceColor) obj.instanceColor.needsUpdate = true;
      }
      draw();
    };
    return () => {
      resize.disconnect();
      controls.dispose();
      box.dispose();
      lit.dispose();
      flat.dispose();
      wire.material.dispose();
      sat.material.dispose();
      lineGeo.dispose();
      for (const mesh of [base, masts, city]) mesh.dispose();
      gl.domElement.removeEventListener("webglcontextlost", props.fail);
      gl.dispose();
      gl.domElement.remove();
    };
  }, []);
  useEffect(() => refresh.current(props), [props]);
  return <div ref={host} className="space85" aria-hidden="true" />;
}
