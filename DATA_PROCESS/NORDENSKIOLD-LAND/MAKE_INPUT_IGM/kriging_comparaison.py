# ============================================================
# AUTOMATIC KRIGING COMPARISON
# ============================================================

import os
import glob
import warnings

import xarray as xr
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon
import matplotlib.pyplot as plt

from pykrige.ok import OrdinaryKriging

from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error

import contextily as ctx


warnings.filterwarnings("ignore")


# ============================================================
# USER PARAMETERS
# ============================================================

glacier_name = "slakbreen"

# ------------------------------------------------------------
# Coordinate system
# ------------------------------------------------------------

EPSG = "EPSG:32633"


# ------------------------------------------------------------
# Grid resolution [m]
# ------------------------------------------------------------

dx = 20


# ------------------------------------------------------------
# GPR subsampling
# ------------------------------------------------------------

STEP = True
step = 50


# ------------------------------------------------------------
# Thickness boundary condition
# ------------------------------------------------------------
# If True:
# add points along the glacier boundary
# with thickness = 0.
#
# The boundary points are spaced at:
#
#     step * BOUNDARY_STEP_FACTOR
#
# Example:
# step = 50 m
# factor = 10
# -> boundary spacing = 500 m
# ------------------------------------------------------------

THICKNESS_BOUNDARY = True
BOUNDARY_STEP_FACTOR = 10

if THICKNESS_BOUNDARY:
    name_boundary = "including_boundary"
else:
    name_boundary = "only_GPR"

# ------------------------------------------------------------
# Cross-validation
# ------------------------------------------------------------

N_FOLDS = 5

# Maximum number of validation points per fold
# Set to None to use all points
MAX_VALIDATION_POINTS = 500


# ------------------------------------------------------------
# PyKrige variogram models
# ------------------------------------------------------------

METHODS = [
    "linear",
    "power",
    "gaussian",
    "spherical",
    "exponential",
    "hole-effect",
]


THICKNESS_TO_SAVE = ["spherical"]
# ============================================================
# GLACIER EXTENTS
# ============================================================

if glacier_name == "dronbreen":

    x_min, x_max, y_min, y_max = [
        536500, 544500,
        8668000, 8677000
    ]

elif glacier_name == "slakbreen":

    x_min, x_max, y_min, y_max = [
        528700, 542000,
        8650200, 8659000
    ]

else:

    raise ValueError(
        f"Unknown glacier: {glacier_name}"
    )


poly_subextent = Polygon([
    (x_min, y_min),
    (x_min, y_max),
    (x_max, y_max),
    (x_max, y_min)
])


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

out_dir = f"{glacier_name}_kriging_comparison"

os.makedirs(
    out_dir,
    exist_ok=True
)


print("\n")
print("=" * 70)
print(f"GLACIER : {glacier_name}")
print("=" * 70)


# ============================================================
# LOAD GLACIER MASK
# ============================================================

path_shp = (
    "~/PhD_Lucie/DATA/"
    "GLACIER_OUTLINES/"
    "CryoClim_GAO_SJ_2001-2010/"
)

mask_path = os.path.join(
    path_shp,
    "CryoClim_GAO_SJ_2001-2010.shp"
)

gdf = gpd.read_file(
    os.path.expanduser(mask_path)
)

gdf = gdf.to_crs(EPSG)


# ------------------------------------------------------------
# Select glacier
# ------------------------------------------------------------

if glacier_name == "slakbreen":

    mask_gdf = gdf[
        gdf["NAME"] == "Slakbreen"
    ].copy()

elif glacier_name == "dronbreen":

    mask_gdf = gdf[
        gdf["NAME"] == "Dronbreen"
    ].copy()


if len(mask_gdf) == 0:

    raise ValueError(
        f"No glacier geometry found for {glacier_name}"
    )


print(
    f"Mask geometry found : {len(mask_gdf)}"
)


# ============================================================
# FUNCTION:
# SAMPLE GLACIER BOUNDARY
# ============================================================

def sample_boundary_points(
    mask_gdf,
    step=500
):
    """
    Sample regularly spaced points along the
    glacier boundary.

    Parameters
    ----------
    mask_gdf : GeoDataFrame
        Glacier polygon(s), projected CRS.

    step : float
        Distance between boundary points [m].

    Returns
    -------
    x_boundary : np.ndarray
        Easting coordinates.

    y_boundary : np.ndarray
        Northing coordinates.
    """

    x_boundary = []
    y_boundary = []

    # --------------------------------------------------------
    # Loop over geometries
    # --------------------------------------------------------

    for geom in mask_gdf.geometry:

        if geom is None:
            continue

        if geom.is_empty:
            continue


        # ====================================================
        # Polygon
        # ====================================================

        if geom.geom_type == "Polygon":

            polygons = [geom]


        # ====================================================
        # MultiPolygon
        # ====================================================

        elif geom.geom_type == "MultiPolygon":

            polygons = list(geom.geoms)


        else:

            continue


        # ----------------------------------------------------
        # Loop over polygons
        # ----------------------------------------------------

        for polygon in polygons:

            # Exterior boundary only
            line = polygon.exterior

            # Distances along boundary
            distances = np.arange(
                0,
                line.length,
                step
            )

            # Add final point if necessary
            if (
                len(distances) == 0
                or distances[-1] < line.length
            ):

                distances = np.append(
                    distances,
                    line.length
                )


            # ------------------------------------------------
            # Interpolate points
            # ------------------------------------------------

            for distance in distances:

                point = line.interpolate(
                    distance
                )

                x_boundary.append(
                    point.x
                )

                y_boundary.append(
                    point.y
                )


    return (
        np.asarray(x_boundary),
        np.asarray(y_boundary)
    )


# ============================================================
# LOAD GPR DATA
# ============================================================

data_dir = os.path.expanduser(
    "~/PhD_Lucie/DATA/GPR/"
    "Mannerfelt_et_al2026/"
    "thickness_cts_points_csv"
)


csv_pattern = os.path.join(
    data_dir,
    f"thickness_cts_points_{glacier_name}*.csv"
)


csv_files = sorted(
    glob.glob(csv_pattern)
)


if len(csv_files) == 0:

    raise FileNotFoundError(
        f"No CSV found for {glacier_name}\n"
        f"Pattern: {csv_pattern}"
    )


print(
    f"\nFound {len(csv_files)} CSV files"
)


# ============================================================
# EMPTY LISTS
# ============================================================

x_gpr = []
y_gpr = []
h_gpr = []
surf_gpr = []
groups_gpr = []


# ============================================================
# READ EACH GPR TRACE
# ============================================================

for csv_file in csv_files:

    print(
        f"Processing: "
        f"{os.path.basename(csv_file)}"
    )


    # --------------------------------------------------------
    # Extract radar line name
    # --------------------------------------------------------

    radar_line = (
        os.path.basename(csv_file)
        .replace(
            "thickness_cts_points_",
            ""
        )
        .replace(
            ".csv",
            ""
        )
    )


    # --------------------------------------------------------
    # Columns to read
    # --------------------------------------------------------

    columns_to_keep = [
        "radar_key",
        "distance",
        "easting",
        "northing",
        "elevation",
        "thickness",
    ]


    df = pd.read_csv(
        csv_file,
        usecols=columns_to_keep
    )


    # --------------------------------------------------------
    # Keep only the requested radar line
    # --------------------------------------------------------

    df = df[
        df["radar_key"] == radar_line
    ].copy()


    # --------------------------------------------------------
    # Remove NaN
    # --------------------------------------------------------

    df = df.dropna(
        subset=[
            "easting",
            "northing",
            "elevation",
            "thickness",
        ]
    )


    # --------------------------------------------------------
    # Store data
    # --------------------------------------------------------

    x_gpr.append(
        df["easting"]
    )

    y_gpr.append(
        df["northing"]
    )

    h_gpr.append(
        df["thickness"]
    )

    surf_gpr.append(
        df["elevation"]
    )


    # --------------------------------------------------------
    # Store radar-line identity
    # --------------------------------------------------------
    # This is important for GroupKFold.
    # All points from the same radar trace
    # belong to the same group.
    # --------------------------------------------------------

    groups_gpr.extend(
        [radar_line] * len(df)
    )


# ============================================================
# CONCATENATE GPR DATA
# ============================================================

x_gpr = pd.concat(
    x_gpr,
    ignore_index=True
).values.astype(float)


y_gpr = pd.concat(y_gpr,ignore_index=True).values.astype(float)


h_gpr = pd.concat(h_gpr,ignore_index=True).values.astype(float)


surf_gpr = pd.concat(surf_gpr,ignore_index=True).values.astype(float)


groups_gpr = np.asarray(groups_gpr)


print("\n")
print("=" * 70)
print("RAW GPR DATA")
print("=" * 70)

print(
    f"GPR points : {len(x_gpr)}"
)

print(
    f"GPR traces : {len(np.unique(groups_gpr))}"
)


# ============================================================
# CHECK CONSISTENCY
# ============================================================

assert len(x_gpr) == len(y_gpr)
assert len(x_gpr) == len(h_gpr)
assert len(x_gpr) == len(surf_gpr)
assert len(x_gpr) == len(groups_gpr)


# ============================================================
# SUBSAMPLE GPR DATA
# ============================================================

if STEP:

    x_gpr = x_gpr[::step]
    y_gpr = y_gpr[::step]
    h_gpr = h_gpr[::step]
    surf_gpr = surf_gpr[::step]
    groups_gpr = groups_gpr[::step]


print("\n")
print("=" * 70)
print("GPR DATA AFTER SUBSAMPLING")
print("=" * 70)

print(
    f"GPR points : {len(x_gpr)}"
)

print(
    f"GPR traces : {len(np.unique(groups_gpr))}"
)


# ============================================================
# CREATE KRIGING DATA
# ============================================================
#
# IMPORTANT:
#
# GPR arrays remain untouched.
#
# For thickness:
#
#     GPR + boundary h=0
#
# For surface:
#
#     GPR only
#
# ============================================================


# ------------------------------------------------------------
# Thickness
# ------------------------------------------------------------

x_thickness = x_gpr.copy()
y_thickness = y_gpr.copy()
h_thickness = h_gpr.copy()


# ------------------------------------------------------------
# Boundary points
# ------------------------------------------------------------

x_boundary = np.array([])
y_boundary = np.array([])


if THICKNESS_BOUNDARY:

    boundary_step = (
        step * BOUNDARY_STEP_FACTOR
    )

    print("\n")
    print("=" * 70)
    print("THICKNESS BOUNDARY")
    print("=" * 70)

    print(
        f"Boundary spacing : "
        f"{boundary_step} m"
    )


    x_boundary, y_boundary = (
        sample_boundary_points(
            mask_gdf,
            step=boundary_step
        )
    )


    h_boundary = np.zeros(
        len(x_boundary)
    )


    # --------------------------------------------------------
    # Add boundary points to thickness data
    # --------------------------------------------------------

    x_thickness = np.concatenate([
        x_thickness,
        x_boundary
    ])


    y_thickness = np.concatenate([
        y_thickness,
        y_boundary
    ])


    h_thickness = np.concatenate([
        h_thickness,
        h_boundary
    ])


    print(
        f"GPR points      : {len(x_gpr)}"
    )

    print(
        f"Boundary points : {len(x_boundary)}"
    )

    print(
        f"Total thickness : {len(x_thickness)}"
    )


else:

    print(
        "\nThickness boundary : OFF"
    )


# ============================================================
# SURFACE DATA
# ============================================================

x_surface = x_gpr.copy()
y_surface = y_gpr.copy()
surf_surface = surf_gpr.copy()


# ============================================================
# CHECK DATA LENGTHS
# ============================================================

assert len(x_thickness) == len(y_thickness)
assert len(x_thickness) == len(h_thickness)

assert len(x_surface) == len(y_surface)
assert len(x_surface) == len(surf_surface)

assert len(x_gpr) == len(y_gpr)
assert len(x_gpr) == len(h_gpr)
assert len(x_gpr) == len(surf_gpr)
assert len(x_gpr) == len(groups_gpr)


# ============================================================
# PRINT DATA RANGES
# ============================================================

print("\n")
print("=" * 70)
print("DATA RANGES")
print("=" * 70)

print(
    "Thickness :",
    np.min(h_thickness),
    "->",
    np.max(h_thickness)
)

print(
    "Surface   :",
    np.min(surf_surface),
    "->",
    np.max(surf_surface)
)

print(
    "GPR traces:",
    len(np.unique(groups_gpr))
)


# ============================================================
# PLOT GPR + BOUNDARY POINTS
# ============================================================

fig, ax = plt.subplots(
    figsize=(12, 10)
)


# ------------------------------------------------------------
# GPR points
# ------------------------------------------------------------

ax.plot(
    x_gpr,
    y_gpr,
    ".",
    markersize=2,
    color="red",
    alpha=0.8,
    label="GPR"
)


# ------------------------------------------------------------
# Boundary points
# ------------------------------------------------------------

if THICKNESS_BOUNDARY:

    ax.plot(
        x_boundary,
        y_boundary,
        ".",
        markersize=4,
        color="blue",
        alpha=0.8,
        label="Boundary h = 0"
    )


ctx.add_basemap(
    ax,
    crs=EPSG,
    source=ctx.providers.Esri.WorldImagery
)


ax.set_xlabel(
    "Easting UTM 33N [m]"
)

ax.set_ylabel(
    "Northing UTM 33N [m]"
)

ax.set_title(
    "GPR measurement points and glacier boundary"
)

ax.legend()


plt.tight_layout()


plt.savefig(
    os.path.join(
        out_dir,
        f"GPR_points_{glacier_name}_{name_boundary}.png"
    ),
    dpi=100
)

plt.close(fig)


# ============================================================
# GRID
# ============================================================

xi = np.arange(
    x_min,
    x_max,
    dx
).astype(float)


yi = np.arange(
    y_min,
    y_max,
    dx
).astype(float)


print("\n")
print(
    f"Grid : {len(xi)} x {len(yi)}"
)


# ============================================================
# VARIOGRAM PLOT FUNCTION
# ============================================================

def save_variogram(
    OK,
    method,
    variable,
    output_file
):

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )


    # --------------------------------------------------------
    # Experimental variogram
    # --------------------------------------------------------

    ax.plot(
        OK.lags,
        OK.semivariance,
        "o",
        markersize=5,
        label="Experimental"
    )


    # --------------------------------------------------------
    # Fitted model
    # --------------------------------------------------------

    lag_model = np.linspace(
        0,
        np.max(OK.lags),
        300
    )


    gamma_model = (
        OK.variogram_function(
            OK.variogram_model_parameters,
            lag_model
        )
    )


    ax.plot(
        lag_model,
        gamma_model,
        "-",
        linewidth=2,
        label=method
    )


    ax.set_xlabel(
        "Distance / lag [m]"
    )

    ax.set_ylabel(
        "Semivariance"
    )

    ax.set_title(
        f"{variable} — {method}"
    )

    ax.grid(
        True,
        alpha=0.3
    )

    ax.legend()


    plt.tight_layout()


    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# KRIGING MAP FUNCTION
# ============================================================

def save_kriging_map(
    OK,
    Zi,
    variable,
    method,
    output_file,
    x_points,
    y_points
):

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )


    # --------------------------------------------------------
    # Kriging result
    # --------------------------------------------------------

    im = ax.imshow(
        Zi,
        extent=[
            xi.min(),
            xi.max(),
            yi.min(),
            yi.max(),
        ],
        origin="lower",
        aspect="equal",
    )


    # --------------------------------------------------------
    # Measurement points
    # --------------------------------------------------------

    ax.plot(
        x_points,
        y_points,
        ".",
        color="black",
        markersize=1,
        alpha=0.3
    )


    ax.set_xlabel(
        "Easting UTM 33N [m]"
    )

    ax.set_ylabel(
        "Northing UTM 33N [m]"
    )

    ax.set_title(
        f"{variable} — Ordinary Kriging — {method}"
    )


    cbar = fig.colorbar(
        im,
        ax=ax
    )

    cbar.set_label(
        variable
    )


    plt.tight_layout()


    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

# ============================================================
# SAVE THICKNESS KRIGING AS NETCDF
# ============================================================

def save_thickness_netcdf(
    Zi,
    xi,
    yi,
    glacier_name,
    resolution,
    method,
    output_dir
):
    """
    Save kriged thickness to NetCDF.

    Parameters
    ----------
    Zi : 2D array
        Kriged thickness.

    xi : 1D array
        Easting coordinates.

    yi : 1D array
        Northing coordinates.

    glacier_name : str
        Glacier name.

    resolution : float
        Grid resolution [m].

    method : str
        Variogram method.

    output_dir : str
        Output directory.
    """

    # --------------------------------------------------------
    # Create xarray DataArray
    # --------------------------------------------------------

    thickness_da = xr.DataArray(
        np.asarray(Zi),
        coords={
            "y": yi,
            "x": xi,
        },
        dims=[
            "y",
            "x",
        ],
        name="thickness",
        attrs={
            "long_name": "Kriged ice thickness",
            "units": "m",
            "glacier": glacier_name,
            "variogram_model": method,
            "grid_resolution": resolution,
            "crs": EPSG,
        }
    )


    # --------------------------------------------------------
    # Create Dataset
    # --------------------------------------------------------

    ds = thickness_da.to_dataset()


    # --------------------------------------------------------
    # Add coordinate metadata
    # --------------------------------------------------------

    ds["x"].attrs = {
        "long_name": "Easting",
        "units": "m",
        "crs": EPSG,
    }

    ds["y"].attrs = {
        "long_name": "Northing",
        "units": "m",
        "crs": EPSG,
    }


    # --------------------------------------------------------
    # Output filename
    # --------------------------------------------------------

    output_file = os.path.join(
        output_dir,
        (
            f"thickness_kriging_"
            f"{glacier_name}_"
            f"{resolution}_"
            f"{method}.nc"
        )
    )


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    ds.to_netcdf(
        output_file
    )

    ds.close()


    print(
        f"Thickness NetCDF saved:\n"
        f"    {output_file}"
    )


# ============================================================
# CROSS VALIDATION
# ============================================================

def cross_validate_kriging(
    x_gpr,
    y_gpr,
    values_gpr,
    groups_gpr,
    method,
    n_folds=5,
    max_validation_points=None,
    x_boundary=None,
    y_boundary=None,
    values_boundary=None,
):
    """
    Grouped cross-validation by GPR radar trace.

    IMPORTANT:
    Boundary points are NEVER used as validation points.

    If boundary points are provided, they are included in
    every training fold as known constraints.

    Parameters
    ----------
    x_gpr, y_gpr, values_gpr
        Real GPR observations.

    groups_gpr
        Radar-line identity for each GPR point.

    method
        PyKrige variogram model.

    x_boundary, y_boundary, values_boundary
        Optional boundary constraints.

    Returns
    -------
    dict
        RMSE, MAE, Bias, N
    """


    # ========================================================
    # CHECK GPR DATA
    # ========================================================

    assert len(x_gpr) == len(y_gpr)
    assert len(x_gpr) == len(values_gpr)
    assert len(x_gpr) == len(groups_gpr)


    # ========================================================
    # NUMBER OF GROUPS
    # ========================================================

    unique_groups = np.unique(
        groups_gpr
    )


    n_folds = min(
        n_folds,
        len(unique_groups)
    )


    if n_folds < 2:

        raise ValueError(
            "Not enough GPR traces for CV."
        )


    # ========================================================
    # GROUP K-FOLD
    # ========================================================

    gkf = GroupKFold(
        n_splits=n_folds
    )


    predictions = []
    observations = []


    # ========================================================
    # FOLDS
    # ========================================================

    for fold, (train_idx, test_idx) in enumerate(
        gkf.split(
            x_gpr,
            values_gpr,
            groups=groups_gpr
        ),
        start=1
    ):

        print(
            f"    fold {fold}/{n_folds} "
            f"({method})"
        )


        # ----------------------------------------------------
        # Limit validation points
        # ----------------------------------------------------

        if (
            max_validation_points is not None
            and len(test_idx) > max_validation_points
        ):

            rng = np.random.default_rng(42)

            test_idx = rng.choice(
                test_idx,
                size=max_validation_points,
                replace=False
            )


        # ====================================================
        # GPR TRAINING DATA
        # ====================================================

        x_train = x_gpr[train_idx]
        y_train = y_gpr[train_idx]
        values_train = values_gpr[train_idx]


        # ====================================================
        # ADD BOUNDARY CONSTRAINTS
        # ====================================================

        if (
            x_boundary is not None
            and len(x_boundary) > 0
        ):

            x_train = np.concatenate([
                x_train,
                x_boundary
            ])

            y_train = np.concatenate([
                y_train,
                y_boundary
            ])

            values_train = np.concatenate([
                values_train,
                values_boundary
            ])


        # ====================================================
        # FIT KRIGING MODEL
        # ====================================================

        OK = OrdinaryKriging(
            x_train,
            y_train,
            values_train,
            variogram_model=method,
            verbose=False,
            enable_plotting=False,
        )


        # ====================================================
        # VALIDATION DATA
        # ====================================================
        # IMPORTANT:
        # ONLY REAL GPR POINTS
        # ====================================================

        x_test = x_gpr[test_idx]
        y_test = y_gpr[test_idx]
        values_test = values_gpr[test_idx]


        # ====================================================
        # PREDICTION
        # ====================================================

        predicted, variance = OK.execute(
            "points",
            x_test,
            y_test
        )


        predictions.extend(
            np.asarray(
                predicted
            ).ravel()
        )

        observations.extend(
            values_test
        )


    # ========================================================
    # ARRAYS
    # ========================================================

    predictions = np.asarray(
        predictions
    )

    observations = np.asarray(
        observations
    )


    # ========================================================
    # ERRORS
    # ========================================================

    errors = (
        predictions
        - observations
    )


    # ========================================================
    # METRICS
    # ========================================================

    rmse = np.sqrt(
        mean_squared_error(
            observations,
            predictions
        )
    )


    mae = mean_absolute_error(
        observations,
        predictions
    )


    bias = np.mean(
        errors
    )


    return {

        "RMSE": rmse,

        "MAE": mae,

        "Bias": bias,

        "N": len(observations),
    }


# ============================================================
# MAIN COMPARISON
# ============================================================

all_results = []


# ============================================================
# VARIABLES
# ============================================================
#
# Thickness:
#     GPR + boundary
#
# Surface:
#     GPR only
#
# ============================================================

variables = {

    "thickness": {

        "x": x_thickness,

        "y": y_thickness,

        "values": h_thickness,

        "x_gpr": x_gpr,

        "y_gpr": y_gpr,

        "values_gpr": h_gpr,

        "x_boundary": (
            x_boundary
            if THICKNESS_BOUNDARY
            else None
        ),

        "y_boundary": (
            y_boundary
            if THICKNESS_BOUNDARY
            else None
        ),

        "values_boundary": (
            np.zeros(len(x_boundary))
            if THICKNESS_BOUNDARY
            else None
        ),

    },


    "surface": {

        "x": x_surface,

        "y": y_surface,

        "values": surf_surface,

        "x_gpr": x_gpr,

        "y_gpr": y_gpr,

        "values_gpr": surf_gpr,

        # NO boundary constraint
        "x_boundary": None,

        "y_boundary": None,

        "values_boundary": None,

    },
}


# ============================================================
# LOOP OVER VARIABLES
# ============================================================

for variable_name, data_var in variables.items():

    print("\n")
    print("=" * 70)
    print(
        f"VARIABLE : "
        f"{variable_name.upper()}"
    )
    print("=" * 70)


    variable_dir = os.path.join(
        out_dir,
        variable_name
    )


    os.makedirs(
        variable_dir,
        exist_ok=True
    )


    # ========================================================
    # TEST EACH VARIOGRAM
    # ========================================================

    for method in METHODS:

        print("\n")
        print(
            f"--- {variable_name} / "
            f"{method} ---"
        )


        # ====================================================
        # FIT VARIOGRAM ON ALL DATA
        # ====================================================

        OK = OrdinaryKriging(
            data_var["x"],
            data_var["y"],
            data_var["values"],
            variogram_model=method,
            verbose=False,
            enable_plotting=False,
        )


        print(
            "Variogram parameters:",
            OK.variogram_model_parameters
        )


        # ====================================================
        # SAVE VARIOGRAM
        # ====================================================

        variogram_file = os.path.join(
            variable_dir,
            f"variogram_{method}_{name_boundary}.png"
        )


        save_variogram(
            OK,
            method,
            variable_name,
            variogram_file
        )


        # ====================================================
        # KRIGING
        # ====================================================

        Zi, variance = OK.execute(
            "grid",
            xi,
            yi
        )


        if (variable_name == "thickness" and THICKNESS_TO_SAVE is not None and method in THICKNESS_TO_SAVE):
            
            save_thickness_netcdf(
                Zi=Zi,
                xi=xi,
                yi=yi,
                glacier_name=glacier_name,
                resolution=dx,
                method=method,
                output_dir=out_dir)

        # ====================================================
        # SAVE KRIGING MAP
        # ====================================================

        map_file = os.path.join(
            variable_dir,
            f"kriging_{method}_{name_boundary}.png"
        )


        save_kriging_map(
            OK,
            Zi,
            variable_name,
            method,
            map_file,
            data_var["x"],
            data_var["y"]
        )


        # ====================================================
        # CROSS VALIDATION
        # ====================================================

        cv = cross_validate_kriging(

            # GPR data ONLY for GroupKFold
            data_var["x_gpr"],
            data_var["y_gpr"],
            data_var["values_gpr"],

            groups_gpr,

            method,

            n_folds=N_FOLDS,

            max_validation_points=(
                MAX_VALIDATION_POINTS
            ),

            # Boundary points are added
            # ONLY to the training sets
            x_boundary=(
                data_var["x_boundary"]
            ),

            y_boundary=(
                data_var["y_boundary"]
            ),

            values_boundary=(
                data_var["values_boundary"]
            ),
        )


        # ====================================================
        # PRINT CV RESULTS
        # ====================================================

        print(
            f"RMSE = "
            f"{cv['RMSE']:.3f}"
        )

        print(
            f"MAE  = "
            f"{cv['MAE']:.3f}"
        )

        print(
            f"Bias = "
            f"{cv['Bias']:.3f}"
        )

        print(
            f"N    = "
            f"{cv['N']}"
        )


        # ====================================================
        # STORE RESULT
        # ====================================================

        all_results.append({

            "glacier":
                glacier_name,

            "variable":
                variable_name,

            "method":
                method,

            "boundary":
                (
                    THICKNESS_BOUNDARY
                    if variable_name == "thickness"
                    else False
                ),

            "RMSE":
                cv["RMSE"],

            "MAE":
                cv["MAE"],

            "Bias":
                cv["Bias"],

            "N_validation":
                cv["N"],

            "variogram_parameters":
                str(
                    OK.variogram_model_parameters
                ),
        })


# ============================================================
# RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(
    all_results
)


results_file = os.path.join(
    out_dir,
    "kriging_model_comparison.csv"
)


results_df.to_csv(
    results_file,
    index=False
)


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("FINAL RESULTS")
print("=" * 70)


for variable_name in variables.keys():

    df = results_df[
        results_df["variable"]
        == variable_name
    ].copy()


    df = df.sort_values(
        "RMSE"
    )


    best = df.iloc[0]


    print("\n")
    print(
        f"VARIABLE : "
        f"{variable_name}"
    )


    print(
        f"BEST MODEL : "
        f"{best['method']}"
    )


    print(
        f"RMSE       : "
        f"{best['RMSE']:.3f}"
    )


    print(
        f"MAE        : "
        f"{best['MAE']:.3f}"
    )


    print(
        f"Bias       : "
        f"{best['Bias']:.3f}"
    )


    print("\nAll models:")


    print(
        df[
            [
                "method",
                "RMSE",
                "MAE",
                "Bias"
            ]
        ].to_string(
            index=False
        )
    )


# ============================================================
# SAVE COMPLETE RESULTS
# ============================================================

print("\n")
print(
    f"Results saved to:\n"
    f"{results_file}"
)


print(
    f"\nPlots saved to:\n"
    f"{out_dir}"
)


print("\nDone.")
