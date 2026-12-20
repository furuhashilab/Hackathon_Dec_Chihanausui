"""
横瀬川流域の土地利用（1976年〜2021年）を地図用データに変換するスクリプト

入力（data/raw/）
  - 国土数値情報 土地利用細分メッシュ（1次メッシュ 5339・5439 の2枚。流域が2枚にまたがるため）
      すべて日本測地系の版を使う
      1976・1987・1991・1997・2006年 … L03-b-YY_MMMM_GML.zip
      2009・2014・2016・2021年      … L03-b-YY_MMMM-tky_GML.zip
  - yokozegawa_basin_boundary.zip   横瀬川流域境界（YOKOZEatlas2026 Issue #3 添付）

マス目のそろえ方
  2021年の日本測地系のマス目を「基準のマス目」にする。
  - 日本測地系の年は、同じ位置のマスをそのまま対応させる（マスの中心の座標で照合）
  - （世界測地系の版を使う場合は、基準のマスの中心を変換し、その点が入るマスの区分を使う仕組みも残してある）

出力（data/processed/）
  - landuse_1976_2021.geojson  流域内の100mメッシュ。各年の区分（lu1976 … lu2021）と、1976→2021の変化
  - landuse_1976_2021.fgb      同じ内容の FlatGeobuf（GISソフト向け）
  - yokozegawa_basin.geojson   流域の境界
  - landuse_summary.csv        1976年と2021年の区分ごとの面積（ha）
  - landuse_timeseries.csv     年ごと・区分ごとの面積（ha）
  - landuse_change_matrix.csv  1976年の区分→2021年の区分 の面積（ha）の表
  - summary.json               地図の説明欄・グラフで使う集計

使い方:  python3 scripts/build_data.py
必要なもの: pip install geopandas pyogrio pyproj shapely
"""
import json
import warnings
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd

warnings.filterwarnings("ignore", message=".*geographic CRS.*")

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

TOKYO = "EPSG:4301"   # 日本測地系
JGD2000 = "EPSG:4612" # 世界測地系（JGD2000）
WGS84 = "EPSG:4326"   # ウェブ地図で使う座標の基準
METRIC = "EPSG:6677"  # 面積計算用（平面直角座標系 第9系）

# --- 区分をそろえる -------------------------------------------------------
# 1976年（昭和51年度）：15区分
CODE_1976 = {
    "1": "田", "2": "畑など", "3": "畑など", "4": "畑など",
    "5": "森林", "6": "荒地", "7": "建物用地", "8": "建物用地",
    "9": "道路・鉄道", "A": "その他の用地", "B": "川・湖沼",
    "C": "川・湖沼", "D": "川・湖沼", "E": "その他の用地", "F": "不明",
}
# 1991・1997・2006年（平成3・9・18年度）：11区分（1文字のコード）
CODE_1991 = {
    "1": "田", "2": "畑など", "5": "森林", "6": "荒地", "7": "建物用地",
    "9": "道路・鉄道", "A": "その他の用地", "B": "川・湖沼",
    "E": "その他の用地", "F": "その他の用地", "G": "ゴルフ場",
}
# 2009年以降：4桁のコード
CODE_2009 = {
    "0100": "田", "0200": "畑など", "0500": "森林", "0600": "荒地",
    "0700": "建物用地", "0901": "道路・鉄道", "0902": "道路・鉄道",
    "1000": "その他の用地", "1100": "川・湖沼", "1400": "その他の用地",
    "1500": "その他の用地", "1600": "ゴルフ場",
}
# 1987年（昭和62年度）：1976年と同じ系統のコード（流域内に出るのは 1〜7, 9, A, B）
CODE_1987 = {**CODE_1976}

# 年ごとの設定：ファイル名のパターン、座標の基準、区分の対応表
YEARS = [
    (1976, "L03-b-76_*_GML.zip",       TOKYO,   CODE_1976),
    (1987, "L03-b-87_*_GML.zip",       TOKYO,   CODE_1987),
    (1991, "L03-b-91_*_GML.zip",       TOKYO,   CODE_1991),
    (1997, "L03-b-97_*_GML.zip",       TOKYO,   CODE_1991),
    (2006, "L03-b-06_[0-9]*_GML.zip",  TOKYO,   CODE_1991),
    (2009, "L03-b-09_*-tky_GML.zip",   TOKYO,   CODE_2009),
    (2014, "L03-b-14_*-tky_GML.zip",   TOKYO,   CODE_2009),
    (2016, "L03-b-16_*-tky_GML.zip",   TOKYO,   CODE_2009),
    (2021, "L03-b-21_*-tky_GML.zip",   TOKYO,   CODE_2009),
]
MESHES = ["5339", "5439"]
CELL_DX = 0.00125     # 100mメッシュの東西の幅（度）＝ 4.5秒
CELL_DY = 1 / 1200    # 100mメッシュの南北の幅（度）＝ 3秒

# 2021年（日本測地系版）は、ほかの年と比べて区分が東西方向にちょうど1マス西にずれている。
# 2016年と比べると、そのままでは一致率40%、1マス東に動かすと92%になる（どの年と比べても同じ向き）。
# そこで2021年は、元データのマスを1マス東に動かしてから対応させる。
SHIFT_CELLS = {2021: (1, 0)}
ORDER = ["森林", "畑など", "田", "荒地", "建物用地", "道路・鉄道",
         "ゴルフ場", "その他の用地", "川・湖沼", "不明"]


def read_year(pattern, crs, basin):
    """その年のzip（5339・5439）を、流域のまわりだけ読み込む。2枚そろっていなければ None"""
    zips = sorted(RAW.glob(pattern))
    if sorted(z.name.split("_")[1].split("-")[0] for z in zips) != MESHES:
        return None
    bbox = tuple(basin.to_crs(crs).total_bounds + [-0.006, -0.006, 0.006, 0.006])
    parts = []
    for zip_path in zips:
        with zipfile.ZipFile(zip_path) as z:
            shp = [n for n in z.namelist() if n.endswith(".shp")][0]
        g = gpd.read_file(f"zip://{zip_path}!{shp}", bbox=bbox)
        if g.crs is None:      # 古い年は座標の基準が書かれていないので指定する
            g = g.set_crs(crs)
        g = g.to_crs(crs)
        g["mesh"] = g.iloc[:, 0].astype(str).str.strip()   # 1列目がメッシュコード
        g["code"] = g.iloc[:, 1].astype(str).str.strip()   # 2列目が土地利用種別コード
        parts.append(g[["mesh", "code", "geometry"]])
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=crs)


def cell_key(gdf, shift=(0, 0)):
    """日本測地系のマスどうしを結びつける鍵（マスの番号）。shift でマスをずらして対応させる"""
    c = gdf.geometry.centroid
    i = (c.x / CELL_DX).apply(lambda v: int(v // 1)) + shift[0]
    j = (c.y / CELL_DY).apply(lambda v: int(v // 1)) + shift[1]
    return i.astype(str) + "," + j.astype(str)


def main():
    # 1) 流域の境界
    with zipfile.ZipFile(RAW / "yokozegawa_basin_boundary.zip") as z:
        name = [n for n in z.namelist() if n.endswith(".geojson")][0]
    basin = gpd.read_file(f"zip://{RAW / 'yokozegawa_basin_boundary.zip'}!{name}")
    basin = basin.set_crs(WGS84, allow_override=True)[["geometry"]]
    poly_tokyo = basin.to_crs(TOKYO).union_all()

    # 2) 基準のマス目：2021年（日本測地系）のうち、中心が流域内にあるマス
    _, pat21, _, codes21 = YEARS[-1]
    grid = read_year(pat21, TOKYO, basin)
    grid = grid[grid.geometry.centroid.within(poly_tokyo)].reset_index(drop=True)
    grid["key"] = cell_key(grid)
    grid["area_ha"] = (grid.to_crs(METRIC).area / 10000).round(3)
    centers_jgd = gpd.GeoDataFrame(geometry=grid.geometry.centroid, crs=TOKYO).to_crs(JGD2000)

    years_done = []
    for year, pattern, crs, codes in YEARS:
        g = read_year(pattern, crs, basin)
        if g is None:
            print(f"  {year}: 5339・5439 がそろっていないので飛ばします")
            continue
        if crs == TOKYO:
            g["key"] = cell_key(g, SHIFT_CELLS.get(year, (0, 0)))
            lu = grid[["key"]].merge(g[["key", "code"]].drop_duplicates("key"), on="key", how="left")["code"]
        else:
            hit = gpd.sjoin(centers_jgd, g[["code", "geometry"]], how="left", predicate="within")
            lu = hit[~hit.index.duplicated()]["code"].reindex(grid.index)
        lu = lu.map(codes).fillna("不明").values
        unknown = (lu == "不明").mean()
        unknown_codes = sorted(set(g["code"]) - set(codes))
        print(f"  {year}: 不明 {unknown:.1%}  対応表にないコード {unknown_codes}")
        grid[f"lu{year}"] = lu
        years_done.append(year)

    grid["changed"] = (grid["lu1976"] != grid["lu2021"]).astype(int)
    grid["change"] = [f"{a}→{b}" if a != b else "変化なし" for a, b in zip(grid.lu1976, grid.lu2021)]

    # 3) ウェブ地図用の座標（世界測地系）に変換して保存
    cols = ["mesh"] + [f"lu{y}" for y in years_done] + ["changed", "change", "area_ha"]
    out = grid[cols + ["geometry"]].to_crs(WGS84)
    out["geometry"] = out.geometry.set_precision(1e-6)
    out.to_file(OUT / "landuse_1976_2021.geojson", driver="GeoJSON",
                layer_options={"COORDINATE_PRECISION": 6, "RFC7946": "YES"})
    out.to_file(OUT / "landuse_1976_2021.fgb", driver="FlatGeobuf")
    basin.to_file(OUT / "yokozegawa_basin.geojson", driver="GeoJSON",
                  layer_options={"COORDINATE_PRECISION": 6, "RFC7946": "YES"})

    # 4) 集計
    ts = pd.DataFrame({y: grid.groupby(f"lu{y}")["area_ha"].sum() for y in years_done}).fillna(0)
    ts = ts.reindex([c for c in ORDER if c in ts.index]).round(1)
    ts.to_csv(OUT / "landuse_timeseries.csv", index_label="区分", encoding="utf-8-sig")

    s = pd.DataFrame({"1976_ha": ts[1976], "2021_ha": ts[2021]})
    s = s[(s["1976_ha"] + s["2021_ha"]) > 0]
    s["差_ha"] = s["2021_ha"] - s["1976_ha"]
    total = float(grid["area_ha"].sum())
    s["1976_%"] = s["1976_ha"] / total * 100
    s["2021_%"] = s["2021_ha"] / total * 100
    s.round(1).to_csv(OUT / "landuse_summary.csv", index_label="区分", encoding="utf-8-sig")

    m = grid.pivot_table(index="lu1976", columns="lu2021", values="area_ha", aggfunc="sum", fill_value=0)
    classes = [c for c in ORDER if c in set(m.index) | set(m.columns)]
    m = m.reindex(index=classes, columns=classes, fill_value=0).round(1)
    m.to_csv(OUT / "landuse_change_matrix.csv", index_label="1976年＼2021年", encoding="utf-8-sig")

    top = (grid[grid.changed == 1].groupby("change")["area_ha"].sum()
           .sort_values(ascending=False).head(10).round(1))
    summary = {
        "years": years_done,
        "timeseries": {c: [float(ts.loc[c, y]) for y in years_done] for c in ts.index},
        "classes": classes,
        "matrix": m.values.tolist(),
        "cells": int(len(grid)),
        "total_ha": round(total, 1),
        "changed_cells": int(grid.changed.sum()),
        "changed_ha": round(float(grid.loc[grid.changed == 1, "area_ha"].sum()), 1),
        "by_class": s.round(1).reset_index().rename(columns={"index": "区分"}).to_dict("records"),
        "top_changes": [{"change": k, "ha": float(v)} for k, v in top.items()],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(ts)
    print({k: summary[k] for k in ["years", "cells", "total_ha", "changed_cells", "changed_ha"]})


if __name__ == "__main__":
    main()
