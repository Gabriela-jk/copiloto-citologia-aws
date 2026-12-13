import json, math, base64, os
D = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(os.path.join(D, "model_params.json")))
C = json.load(open(os.path.join(D, "config.json")))
HTML = open(os.path.join(D, "index.html"), encoding="utf-8").read()
NAMES = {"radius_mean": "Radio medio", "texture_mean": "Textura media",
         "concave_points_mean": "Puntos cóncavos medios", "area_mean": "Área media",
         "smoothness_mean": "Suavidad media", "perimeter_worst": "Perímetro (valor más extremo)"}

def resp(code, body, ctype="application/json"):
    return {"statusCode": code, "headers": {"Content-Type": ctype + "; charset=utf-8", "Cache-Control": "no-store"}, "body": body}

def predict(v):
    z, contrib = P["intercept"], {}
    for f, m, s, w in zip(P["features"], P["mean"], P["scale"], P["coef"]):
        contrib[f] = w * (v[f] - m) / s
        z += contrib[f]
    z = max(-30.0, min(30.0, z))
    p = 1 / (1 + math.exp(-z))
    zone = "bajo" if p < P["low"] else "alto" if p > P["high"] else "incierto"
    top = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)[:2]
    drivers = [{"nombre": NAMES[f], "efecto": "sube" if c > 0 else "baja"} for f, c in top]
    warn = [NAMES[f] for f in P["features"] if not (C["rangos"][f]["min"] <= v[f] <= C["rangos"][f]["max"])]
    return {"zona": zone, "probabilidad": round(p, 4), "factores": drivers, "fuera_de_rango": warn}

def lambda_handler(event, context):
    http = event.get("requestContext", {}).get("http", {})
    method, path = http.get("method", "GET"), event.get("rawPath", "/")
    if method == "GET" and path == "/":
        return resp(200, HTML, "text/html")
    if method == "GET" and path == "/config":
        return resp(200, json.dumps({"features": P["features"], "rangos": C["rangos"], "ejemplos": C["ejemplos"], "nombres": NAMES}))
    if method == "POST" and path == "/predict":
        try:
            raw = event.get("body") or "{}"
            if event.get("isBase64Encoded"): raw = base64.b64decode(raw).decode()
            data = json.loads(raw)
            v = {f: float(data[f]) for f in P["features"]}
            if not all(math.isfinite(x) and x >= 0 for x in v.values()): raise ValueError
        except Exception:
            return resp(400, json.dumps({"error": "Revisa que los 6 campos sean números válidos (no negativos)."}))
        return resp(200, json.dumps(predict(v)))
    return resp(404, json.dumps({"error": "No encontrado"}))
