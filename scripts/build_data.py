"""
横瀬川流域の土地利用（1976年・2021年）を地図用データに変換するスクリプト

入力（data/raw/）
  - L03-b-76_5339_GML.zip, L03-b-76_5439_GML.zip
        国土数値情報 土地利用細分メッシュ 1976年（昭和51年度）日本測地系
  - L03-b-21_5339-tky_GML.zip, L03-b-21_5439-tky_GML.zip
        国土数値情報 土地利用細分メッシュ 2021年（令和3年度）日本測地系
    ※流域が1次メッシュ5339と5439にまたがるので、両方を使う
  - yokozegawa_basin_boundary.zip  横瀬川流域境界（YOKOZEatlas2026 Issue #3 添付）

出力（data/processed/）
  - landuse_1976_2021.geojson  流域内の100mメッシュ。1976年・2021年の区分と「変化したか」を持つ
  - yokozegawa_basin.geojson   流域の境界
  - landuse_summary.csv        区分ごとの面積（ha）の比較表
  - landuse_change_matrix.csv  1976年の区分→2021年の区分 の面積（ha）の表
  - landuse_1976_2021.fgb      上のメッシュと同じ内容の FlatGeobuf（GISソフト向け）

使い方:  python3 scripts/build_data.py
必要なもの: pip install geopandas pyogrio pyproj shapely
"""
import json
import warnings
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

TOKYO = "EPSG:4301"   # 日本測地系（元データの座標の基準）
WGS84 = "EPSG:4326"   # ウェブ地図で使う座標の基準
METRIC = "EPSG:6677"  # 面積計算用（平面直角座標系 第9系）

# --- 区分をそろえる -------------------------------------------------------
# 1976年（昭和51年度）は15区分、2021年は別のコード。共通の区分にまとめる。
CODE_1976 = {
    "1": "田", "2": "畑など", "3": "畑など", "4": "畑など",
    "5": "森林", "6": "荒地", "7": "建物用地", "8": "建物用地",
    "9": "道路・鉄道", "A": "その他の用地", "B": "川・湖沼",
    "C": "川・湖沼", "D": "川・湖沼", "E": "その他の用地", "F": "不明",
}
CODE_2021 = {
    "0100": "田", "0200": "畑など", "0500": "森林", "0600": "荒地",
    "0700": "建物用地", "0901": "道路・鉄道", "0902": "道路・鉄道",
    "1000": "その他の用地", "1100": "川・湖沼", "1400": "その他の用地",
    "1500": "その他の用地", "1600": "ゴルフ場",
}
ORDER = ["森林", "畑など", "田", "荒地", "建物用地", "道路・鉄道",
         "ゴルフ場", "その他の用地", "川・湖沼", "不明"]


def read_year(pattern, bbox):
    """その年のzip（5339, 5439 など複数あってもOK）の中のシェープファイルを、流域のまわりだけ読み込む"""
    parts = []
    for zip_path in sorted(RAW.glob(pattern)):
        with zipfile.ZipFile(zip_path) as z:
            shp = [n for n in z.namelist() if n.endswith(".shp")][0]
        g = gpd.read_file(f"zip://{zip_path}!{shp}", bbox=bbox)
        if g.crs is None:      # 1976年版は座標の基準が書かれていないので日本測地系を指定
            g = g.set_crs(TOKYO)
        print(f"  {zip_path.name}: {len(g)} マス")
        parts.append(g.to_crs(TOKYO))
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=TOKYO)


def cell_key(gdf):
    """2つの年のマス目を結びつける鍵（マスの中心の座標）"""
    c = gdf.geometry.centroid
    return (c.x.round(6).astype(str) + "," + c.y.round(6).astype(str))


def main():
    # 1) 流域の境界
    with zipfile.ZipFile(RAW / "yokozegawa_basin_boundary.zip") as z:
        name = [n for n in z.namelist() if n.endswith(".geojson")][0]
    basin = gpd.read_file(f"zip://{RAW / 'yokozegawa_basin_boundary.zip'}!{name}")
    basin = basin.set_crs(WGS84, allow_override=True)[["geometry"]]
    basin_tokyo = basin.to_crs(TOKYO)
    bbox = tuple(basin_tokyo.total_bounds + [-0.005, -0.005, 0.005, 0.005])

    # 2) 土地利用メッシュ（どちらも日本測地系なので、マス目がぴったり重なる）
    g76 = read_year("L03-b-76_*_GML.zip", bbox)
    g21 = read_year("L03-b-21_*-tky_GML.zip", bbox)

    # 3) 流域の中のマスだけ残す（マスの中心が流域内にあるもの）
    #    緯度経度のままでも、100mのマスの中心を求めるだけなので誤差は問題にならない
    poly = basin_tokyo.union_all()
    warnings.filterwarnings("ignore", message=".*geographic CRS.*")
    g76 = g76[g76.geometry.centroid.within(poly)].copy()
    g21 = g21[g21.geometry.centroid.within(poly)].copy()

    g76["key"] = cell_key(g76)
    g21["key"] = cell_key(g21)
    g76["lu1976"] = g76["L03b_002"].map(CODE_1976).fillna("不明")
    g21["lu2021"] = g21["L03b_002"].map(CODE_2021).fillna("不明")

    cells = g21[["key", "L03b_001", "lu2021", "geometry"]].merge(
        g76[["key", "lu1976"]], on="key", how="left")
    cells["lu1976"] = cells["lu1976"].fillna("不明")
    cells["changed"] = (cells["lu1976"] != cells["lu2021"]).astype(int)
    cells["change"] = cells.apply(
        lambda r: f"{r.lu1976}→{r.lu2021}" if r.changed else "変化なし", axis=1)
    cells = cells.rename(columns={"L03b_001": "mesh"}).drop(columns="key")

    # 4) 面積（ha）を計算
    area_ha = cells.to_crs(METRIC).area / 10000
    cells["area_ha"] = area_ha.round(3)

    # 5) ウェブ地図用の座標（世界測地系）に変換して保存
    out = cells.to_crs(WGS84)
    out["geometry"] = out.geometry.set_precision(1e-6)
    out[["mesh", "lu1976", "lu2021", "changed", "change", "area_ha", "geometry"]].to_file(
        OUT / "landuse_1976_2021.geojson", driver="GeoJSON",
        layer_options={"COORDINATE_PRECISION": 6, "RFC7946": "YES"})
    out[["mesh", "lu1976", "lu2021", "changed", "change", "area_ha", "geometry"]].to_file(
        OUT / "landuse_1976_2021.fgb", driver="FlatGeobuf")
    basin.to_file(OUT / "yokozegawa_basin.geojson", driver="GeoJSON",
                  layer_options={"COORDINATE_PRECISION": 6, "RFC7946": "YES"})

    # 6) 集計表
    a76 = cells.groupby("lu1976")["area_ha"].sum()
    a21 = cells.groupby("lu2021")["area_ha"].sum()
    s = pd.DataFrame({"1976_ha": a76, "2021_ha": a21}).fillna(0)
    s = s.reindex([c for c in ORDER if c in s.index])
    s["差_ha"] = s["2021_ha"] - s["1976_ha"]
    total = s["1976_ha"].sum()
    s["1976_%"] = s["1976_ha"] / total * 100
    s["2021_%"] = s["2021_ha"] / total * 100
    s.round(1).to_csv(OUT / "landuse_summary.csv", index_label="区分", encoding="utf-8-sig")

    top = (cells[cells.changed == 1].groupby("change")["area_ha"].sum()
           .sort_values(ascending=False).head(10).round(1))
    # 1976年の区分 → 2021年の区分 の面積（ha）の表（行=1976年、列=2021年）
    m = cells.pivot_table(index="lu1976", columns="lu2021", values="area_ha",
                          aggfunc="sum", fill_value=0)
    classes = [c for c in ORDER if c in set(m.index) | set(m.columns)]
    m = m.reindex(index=classes, columns=classes, fill_value=0).round(1)
    m.to_csv(OUT / "landuse_change_matrix.csv", index_label="1976年＼2021年", encoding="utf-8-sig")

    summary = {
        "classes": classes,
        "matrix": m.values.tolist(),
        "cells": int(len(cells)),
        "total_ha": round(float(total), 1),
        "changed_cells": int(cells.changed.sum()),
        "changed_ha": round(float(cells.loc[cells.changed == 1, "area_ha"].sum()), 1),
        "by_class": s.round(1).reset_index().rename(columns={"index": "区分"}).to_dict("records"),
        "top_changes": [{"change": k, "ha": float(v)} for k, v in top.items()],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(s.round(1))
    print(top)
    print({k: summary[k] for k in ["cells", "total_ha", "changed_cells", "changed_ha"]})


if __name__ == "__main__":
    main()
