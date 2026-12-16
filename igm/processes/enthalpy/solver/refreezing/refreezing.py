#!/usr/bin/env python3

from omegaconf import DictConfig

from igm.common import State
from .utils import compute_heat_refreeze_tf, compute_firn_depth
import tensorflow as tf

def compute_refreezing_heat(cfg: DictConfig, state: State) -> None:
    """
    Update enthalpy field for refreezing water in the firn over a time step.

    Add to the enthalpy field a term corresponding to the refreezing of percolating water in the firn.

    Updates state.E (J kg^-1).
    """

    depth = state.iceflow.discr_v.enthalpy.depth * state.thk[None, ...] #depht of each cell
    max_depth_firn = cfg.processes.enthalpy.surface.depth_firn

    ## 2 D firn mask
    if hasattr(state, "ela"):
         ela = state.ela
    else:
        ela = cfg.processes.enthalpy.surface.ela
         
    if hasattr(cfg.processes, "my_smb_accpdd") :#& cfg.processes.enthalpy.surface.use_accpdd == True:
        frac_refreezing = cfg.processes.my_smb_accpdd.surface.refreeze_factor
    else:
        frac_refreezing = cfg.processes.enthalpy.surface.refreezing_water
        
   

    
    if hasattr(state, "firn_mask"):
        mask_above_ela = state.firn_mask
    else:
        mask_above_ela = state.usurf > ela
        
    exp = cfg.processes.enthalpy.surface.firn_depth_exponent
    if exp == 0:
        firn_depth = cfg.processes.enthalpy.surface.depth_firn
        firn_depth_mask = depth <= firn_depth
    else:
        firn_depth = compute_firn_depth(max_depth_firn,mask_above_ela,exponent=exp)
        firn_depth_mask = depth <= firn_depth[None, ...]


    firn_mask = firn_depth_mask & mask_above_ela[None, ...]

   
    
        
    L_ice = cfg.processes.enthalpy.thermal.L_ice
    rho_w = cfg.processes.enthalpy.drainage.water_density
    rho_i = cfg.processes.iceflow.physics.ice_density

    heat = frac_refreezing*L_ice *rho_w/rho_i  #compute_heat_refreeze_tf(frac_refreezing,omega,L_ice)
    state.refreezing_heat = heat * tf.cast(firn_mask, state.E.dtype)
    
    #refreezed_water = frac_refreezing * tf.cast(firn_mask, state.omega.dtype)
    #state.omega = state.omega - refreezed_water  ## Inutile car omega est calculé a partir de l'enthalpy

    state.E += state.refreezing_heat 
