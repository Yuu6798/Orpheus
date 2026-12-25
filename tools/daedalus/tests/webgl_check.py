"""Serve a fresh synthetic WebGL regression fixture only, on loopback. No filesystem routes.

Open the printed URL for the interactive version and /check for the GPU/CPU comparison.
"""

import argparse
import json
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

from daedalus.demo import demo
from daedalus.exporters.blender import blender
from daedalus.rig.jacobian import deform
from daedalus.viewer.builder import pack


def fixture(executable=None, model3d=None, terpsichore=None):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "synthetic"
        if terpsichore:
            from interop import choreography

            from daedalus.build import build

            spec, _ = choreography(d, terpsichore)
            take = d / "animated"
            build(spec, take)
        else:
            demo(d, detailed=True)
            take = d / "take"
        with np.load(take / "model.npz") as archive:
            mesh = dict(archive)
        with np.load(take / "poses.npz") as track:
            poses = track["matrices"]
        frame = poses[len(poses) // 3]
        expected = {
            k: [pack(a) for a in deform(mesh, frame, corrected=k == "corrected")] for k in ("corrected", "plain")
        }
        sample = (take / "viewer.html").read_text("utf-8")
        proof = sample.replace('location.hash==="#proof"', "true").replace(
            "out.textContent=JSON.stringify(proof);",
            """
        const reference=EXPECTED;
        let report={},pass=true,difference=0;
        for(const mode of ["corrected","plain"])for(let i=0;i<2;i++){
          const result=decode(proof[mode][i]),cpu=decode(reference[mode][i]);
          let error=0;
          for(let j=0;j<cpu.length;j++)error=Math.max(error,Math.abs(result[j]-cpu[j]));
          report[mode+(i?"Normals":"Vertices")]=error;
          if(!(error<(i?.005:.00001)))pass=false;
        }
        const a=decode(proof.corrected[1]),b=decode(proof.plain[1]);
        for(let i=0;i<a.length;i++)difference=Math.max(difference,Math.abs(a[i]-b[i]));
        report.normalDifference=difference;
        report.passed=pass&&difference>0.001;
        out.textContent=JSON.stringify(report);
        """.replace("EXPECTED", json.dumps(expected)),
        )
        pages = {"/": sample.encode(), "/check": proof.encode()}
        if executable:
            result = blender(
                take,
                d / "roundtrip",
                executable,
                model3d=model3d,
                views="portrait,oblique",
                frame=40 if terpsichore else 17,
            )
            if not result["technical_pass"]:
                raise ValueError(result)
            pages["/compare"] = (d / "roundtrip/comparison.html").read_bytes()
        return pages


def serve(port, executable, model3d, terpsichore):
    content = fixture(executable, model3d, terpsichore)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in content:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(content[self.path])))
            self.end_headers()
            self.wfile.write(content[self.path])

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        for path in content:
            print(f"http://127.0.0.1:{server.server_port}{path}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--port", type=int, default=0)
    cli.add_argument("--executable", type=Path)
    cli.add_argument("--model3d", type=Path)
    cli.add_argument("--terpsichore", type=Path)
    serve(**vars(cli.parse_args()))
