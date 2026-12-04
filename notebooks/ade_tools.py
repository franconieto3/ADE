"""
ade_tools.py
Herramientas para el curso Análisis de Datos Espaciales (UNSAM).
Este módulo crece a lo largo del cuatrimestre.
"""
import numpy as np
import matplotlib.pyplot as plt
import rasterio
import os

def escalar(array, p=2, nodata=None):
    """
    Escala un array 2D al rango [0, 1] usando los percentiles p y 100-p.
    Los valores extremos se recortan (clip) a 0 y 1 respectivamente.

    Parámetros
    ----------
    array  : np.ndarray 2D
    p      : float — percentil de corte inferior (default 2)
    nodata : valor a ignorar en el cálculo (default None)

    Retorna
    -------
    np.ndarray 2D de float64 en [0, 1]
    """
    datos = array[array != nodata].ravel() if nodata is not None else array.ravel()
    vmin  = np.nanpercentile(datos, p)
    vmax  = np.nanpercentile(datos, 100 - p)
    return np.clip((array - vmin) / (vmax - vmin), 0, 1)


def componer_rgb(imagen, bandas, pmax=98, pmin=0):
    """
    Compone una imagen RGB usando una escala COMÚN para las tres bandas.

    vmin = 0 por defecto (reflectancias no son negativas).
    vmax = percentil p del máximo entre los percentiles de cada banda.

    Al usar el mismo vmax para los tres canales se preserva el balance
    de color real: una banda con poca reflectancia no se amplifica
    artificialmente respecto a las demás.

    Parámetros
    ----------
    imagen : np.ndarray (bandas, filas, columnas)
    bandas : lista de tres índices [idx_R, idx_G, idx_B]
    p      : percentil para calcular vmax (default 98)
    vmin   : valor mínimo de recorte (default 0)
    """
    vmax = max(np.nanpercentile(imagen[b], pmax) for b in bandas)
    vmin = min(np.nanpercentile(imagen[b], pmin) for b in bandas)
    return np.stack([np.clip((imagen[b] - vmin) / (vmax - vmin), 0, 1)
                     for b in bandas], axis=-1)


def ecualizar_rgb(imagen, bandas, p=2):
    """
    Compone una imagen RGB ecualizando CADA BANDA INDEPENDIENTEMENTE.

    Útil cuando se combinan bandas con rangos muy distintos, por ejemplo
    al mezclar bandas de reflectancia con índices espectrales.

    Parámetros
    ----------
    imagen : np.ndarray (bandas, filas, columnas)
    bandas : lista de tres índices [idx_R, idx_G, idx_B]
    p      : percentil de ecualización por banda (default 2)
    """
    return np.stack([escalar(imagen[b], p=p) for b in bandas], axis=-1)

def guardar_geotiff(fn, array, perfil_referencia, nodata=None, nombres_bandas=None):
    """
    Guarda un array como GeoTIFF georeferenciado con nombres de banda opcionales.
    """
    if os.path.dirname(fn):
        os.makedirs(os.path.dirname(fn), exist_ok=True)
    if array.ndim == 2:
        array = array[np.newaxis, :, :]
    perfil = perfil_referencia.copy()
    perfil.update({
        'driver': 'GTiff', 'dtype': array.dtype,
        'count': array.shape[0], 'height': array.shape[1], 'width': array.shape[2],
    })
    if nodata is not None:
        perfil['nodata'] = nodata
    with rasterio.open(fn, 'w', **perfil) as dst:
        dst.write(array)
        if nombres_bandas:
            for i, nombre in enumerate(nombres_bandas):
                dst.set_band_description(i + 1, nombre)
    print(f'Guardado: {fn}  ({array.shape[1]}×{array.shape[2]} px, {array.shape[0]} banda/s)')

def estadisticas_zonales(fn_raster, gdf, stats=('mean','median','std'), banda=1):
    """
    Para cada geometría de gdf, extrae los píxeles de la banda indicada de fn_raster
    y devuelve un DataFrame con los estadísticos pedidos.

    Parámetros
    ----------
    fn_raster : str — path al GeoTIFF
    gdf       : GeoDataFrame — debe estar en el mismo CRS que el raster
    stats     : tupla de strings entre {'mean','median','std','min','max','n_validos'}
    banda     : int (1-indexed)

    Notas
    -----
    - Si un polígono no tiene píxeles válidos (todos NoData o fuera del raster),
      devuelve NaN en los estadísticos y 0 en 'n_validos'. No lanza excepción.
    - La geometría del gdf y el raster deben compartir el mismo CRS. Verificamos adentro.
    """
    import rasterio
    from rasterio.mask import mask as rasterio_mask
    import numpy as np

    funcs = {'mean':np.nanmean, 'median':np.nanmedian, 'std':np.nanstd,
             'min':np.nanmin, 'max':np.nanmax,
             'n_validos': lambda a: int(np.sum(~np.isnan(a)))}

    resultados = {s: [] for s in stats}

    with rasterio.open(fn_raster) as src:
        if src.crs != gdf.crs:
            raise ValueError(f'CRS no coinciden: raster={src.crs}, gdf={gdf.crs}')
        nodata = src.nodata
        for geom in gdf.geometry:
            try:
                recorte, _ = rasterio_mask(src, [geom.__geo_interface__],
                                            crop=True, filled=True)
                arr = recorte[banda-1].astype(float)
                if nodata is not None:
                    arr[arr == nodata] = np.nan
                validos = arr[~np.isnan(arr)]
                if validos.size == 0:
                    for s in stats: resultados[s].append(np.nan if s != 'n_validos' else 0)
                    continue
                for s in stats: resultados[s].append(funcs[s](validos))
            except (ValueError, Exception):
                for s in stats: resultados[s].append(np.nan if s != 'n_validos' else 0)

    import pandas as pd
    return pd.DataFrame(resultados, index=gdf.index)

def extraer_pixeles_por_roi(fn_raster, gdf_rois, columna_clase='clase'):
    """
    Extrae píxeles de todas las bandas de fn_raster dentro de cada ROI de gdf_rois.
    Devuelve:
      X     : array (n_pixels, n_bandas)
      y     : array (n_pixels,) con la clase como string
      ids   : array (n_pixels,) con el id del polígono ROI origen (para K-fold espacial en NB08)

    Implementación: usa rasterio.mask.mask con filled=False, que devuelve un
    MaskedArray con la máscara correcta. Esto evita el caso borde donde un
    píxel real tiene valor 0 en alguna banda y sería descartado erróneamente
    si asumiéramos nodata=0.
    """
    import rasterio
    from rasterio.mask import mask as rasterio_mask
    import numpy as np

    X_list, y_list, id_list = [], [], []
    with rasterio.open(fn_raster) as src:
        if src.crs != gdf_rois.crs:
            raise ValueError(f'CRS no coinciden: raster={src.crs}, gdf_rois={gdf_rois.crs}')
        for idx, row in gdf_rois.iterrows():
            # filled=False devuelve (MaskedArray, transform).
            # np.ma.getmaskarray garantiza un array booleano aunque el MaskedArray
            # tenga mask=False escalar (ocurre cuando el raster no declara nodata).
            recorte, _ = rasterio_mask(src, [row.geometry.__geo_interface__],
                                        crop=True, filled=False)
            mask_arr = np.ma.getmaskarray(recorte)
            # Válido = no enmascarado en NINGUNA banda
            validos = ~np.any(mask_arr, axis=0)
            px = np.asarray(recorte.data)[:, validos].T   # (n_px, n_bandas)
            if px.shape[0] == 0:
                continue
            X_list.append(px)
            y_list.append(np.full(px.shape[0], row[columna_clase]))
            id_list.append(np.full(px.shape[0], idx))

    return np.vstack(X_list), np.concatenate(y_list), np.concatenate(id_list)

def jeffries_matusita(X1, X2):
    """
    Distancia de Jeffries-Matusita entre dos matrices de features.
    X1, X2: arrays (n, d) con una fila por observación.
    Usa slogdet para estabilidad numérica con covarianzas casi singulares.
    """
    mu1, mu2 = X1.mean(axis=0), X2.mean(axis=0)
    S1, S2   = np.cov(X1.T), np.cov(X2.T)
    S        = (S1 + S2) / 2
    delta    = mu1 - mu2

    t1 = 0.125 * delta @ np.linalg.solve(S, delta)

    sign_S,  logdet_S  = np.linalg.slogdet(S)
    sign_S1, logdet_S1 = np.linalg.slogdet(S1)
    sign_S2, logdet_S2 = np.linalg.slogdet(S2)

    if sign_S <= 0 or sign_S1 <= 0 or sign_S2 <= 0:
        return np.nan

    t2 = 0.5 * (logdet_S - 0.5 * (logdet_S1 + logdet_S2))
    B  = t1 + t2
    return 2 * (1 - np.exp(-B))

