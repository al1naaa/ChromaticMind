# Browser demo

From the repository root, run `python3 -m http.server 8000 --bind 127.0.0.1 --directory demo/site` and open [localhost](http://127.0.0.1:8000). The page loads the local ONNX model and WebAssembly runtime. The [single-file release](https://github.com/al1naaa/ChromaticMind/releases/tag/v1.0.0) also works offline without a server.

[Film_Demo.html](Film_Demo.html) is a lightweight viewer of the 30 saved pairs. It uses archived predictions. Download it and open locally.

## Rebuild the ONNX model

With the Python environment active, run from the repository root:

```bash
python -m pip install onnx
python demo/export/export.py
python demo/export/half.py
```

This writes the full and compressed models to `demo/export/build/`. The compressed version stores large weights in half precision. Export does not overwrite the bundled demo. If retraining, update both `site/model.onnx` and the ANFIS parameters in `site/data.js` from `cm16.onnx` and `anfis.json`, and regenerate the frame summaries. The single-file release is a fixed snapshot.
