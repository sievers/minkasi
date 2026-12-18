"""
Example script that generates timestreams and then fits them with CutsCompact, tsJumps, and tsPolyScan.

timestreams are:
 + white noise 
 + polynomial per scan
 + cut samples
 + DC steps (during cut samples)

Will produce a plot showing raw data and the resulting residual

skip to line ~100 to ignore the fake data generation...

"""

import minkasi
import numpy as np
import matplotlib.pyplot as plt

n_det = 2
scan_len = [1000,1200,900]
poly_order = 4
step_size = 0.5

line_colors = ['blue', 'orange']


fig, axs = plt.subplots(3,1, sharex=True, figsize=(10,10))


full_data = []
full_mask = []
full_steps = []
full_coeffs = []
for det in range(n_det):
    det_data = []
    det_mask = []
    det_coefs = []
    det_steps = []
    for scan in scan_len:
        # create some data that has polynomials per scan
        t= np.linspace(-1,1,scan)
        coeffs = np.random.randn(poly_order + 1)
        # coeffs = coeffs * np.exp(-np.linspace(1, 10, coeffs.size))
        # coeffs = coeffs / np.linspace(1, 10, coeffs.size)**2
        coeffs[0] = 0
        det_coefs.append(coeffs)
        dat = np.polynomial.legendre.legval(t, coeffs)
        dat -= dat[0]
        init_step = np.random.randn(1)*step_size
        dat += init_step
        det_steps.append(init_step)
        
        #create a mask
        mask = np.ones(dat.shape, dtype = bool)
        mask[:10] = False
        mask[-10:] = False
        mask_seg_n = 5
        mask_max_size = 100
        masked_points_random = np.random.randint(mask_max_size//2, mask.size-mask_max_size//2,mask_seg_n)
        masked_sizes_random = np.random.randint(2,mask_max_size, mask_seg_n)
        for p, s in zip(masked_points_random, masked_sizes_random):
            mask[p-s//2:p+s//2] = False
            step = np.random.randn(1)*step_size
            dat[p:] += step
            det_steps.append(step)
        det_data.append(dat)
        det_mask.append(mask)
            
    det_data = np.concatenate(det_data)
    det_data += np.random.randn(det_data.size)*0.1
    full_data.append(det_data)
    det_mask = np.concatenate(det_mask)
    full_mask.append(det_mask)
    det_steps = np.concatenate(det_steps)
    full_steps.append(det_steps)
    det_coefs = np.array(det_coefs)
    full_coeffs.append(det_coefs)
full_data = np.array(full_data)
full_mask = np.array(full_mask)
full_steps = np.array(full_steps)
full_coeffs = np.array(full_coeffs)
scan_num = np.concatenate([[i,]*s_l for i,s_l in enumerate(scan_len)])

for i in range(full_data.shape[0]):
    left = np.argwhere(np.diff(full_mask[i,:].astype(int)) == -1).flatten()
    right = np.argwhere(np.diff(full_mask[i,:].astype(int)) == 1).flatten()
    for l,r in zip(left[:], right[1:]):
        axs[0].axvspan(l,r, alpha=0.1, color = line_colors[i])
    axs[0].axvspan(l,r, 0, 0, alpha=0.1, color = line_colors[i], label = f'mask det {i}')
    axs[0].plot(full_data[i,:], color = line_colors[i], label = f'det {i}')

for scan_idx in np.argwhere(np.diff(scan_num)).flatten():
    axs[0].axvline(scan_idx, color='red')
axs[0].axvline(scan_idx, 0, 0, color='red', label = 'scan edges')
axs[0].set_ylabel("Raw Data")
axs[0].legend()


#create the TOD object for minkasi
minkasi_data = {
    'dat_calib' : full_data,
    'mask' : full_mask,
    'scan_number': scan_num,
    'fname' : "hello jon"
}
tods = minkasi.tods.core.TodVec()
tod = minkasi.tods.core.Tod(minkasi_data)
minkasi_data = minkasi.tods.processing.truncate_tod(minkasi_data)
tods.add_tod(tod)

# here maps is "generalized" as there is no actual map
# its just nuisance param maps
maps = minkasi.maps.Mapset()

#such as cuts
cuts_ind=maps.nmap
cuts=minkasi.mapmaking.timestream.tsModel(tods,minkasi.tods.cuts.CutsCompact)
for tod in tods.tods:
    cuts.data[tod.info['fname']].cuts_from_array(tod.info['mask'])
    cuts.data[tod.info['fname']].get_imap()
maps.add_map(cuts)

#jumps
jumps_ind = maps.nmap
jumps = minkasi.mapmaking.timestream.tsModel(tods, minkasi.mapmaking.timestream.tsJumps)
for tod in tods.tods:
    jumps.data[tod.info['fname']].jumps_from_array(tod.info['mask'])
    jumps.data[tod.info['fname']].get_imap()
maps.add_map(jumps)

#and polynomials
poly_ind = maps.nmap
poly = minkasi.mapmaking.timestream.tsModel(tods, minkasi.mapmaking.timestream.tsPolyScan, no_dc=True, order = poly_order)
maps.add_map(poly)


#bootstrap the noise to make it happy...
for tod in tods.tods:
    tod.set_noise(minkasi.mapmaking.noise.NoiseWhite)
    tod.noise.sigs[:] = 1
    tod.noise.weights[:] = 1


#and then solve with PCG
rhs=maps.copy()
tods.make_rhs(rhs)


# these nuisance parameters are fairly easy to "seed" with something reasonable
x0=rhs.copy()
x0.clear()

#for example 
cut_map_x0 = x0.maps[cuts_ind].data['hello jon']
# for cuts A^T and inverses? or something like that
cut_map_x0.tod2map(tod, None)
jump_map_x0 = x0.maps[jumps_ind].data['hello jon']
# the jump model has a manual prior impl
jump_map_x0.get_naive_prior(tod)

#plot the first guess to show its kinda working
for tod in tods.tods:
    mat = 0 * tod.get_data()
    for mm in x0.maps:
        mm.map2tod(tod, mat)
    data_original = tod.get_data()
    clean =  data_original - mat
    # plt.plot(data_original[0, :])
    # # plt.figure()
    for i in list(range(clean.shape[0]))[:]:
        axs[1].plot(clean[i, :], color = line_colors[i])
    # plt.show()
axs[1].set_ylabel("x0 Residual")


#run PCG!
mapset_out=minkasi.mapmaking.run_pcg(rhs,x0,tods,maxiter=250)




#compare the poly coeffs
recovered_coeffs = mapset_out.maps[poly_ind].data['hello jon'].params # should be nvec x ndet
param_error = np.abs(full_coeffs[0,:,1:] - recovered_coeffs[:,0].reshape(3,4))
print("coeffs error (should be small):")
print(param_error)


# and plot the resulting residuals to see if it worked
# one might consider wanting to filter a second time now?
for tod in tods.tods:
    mat = 0 * tod.get_data()
    for mm in mapset_out.maps:
        mm.map2tod(tod, mat)
    data_original = tod.get_data()
    clean =  data_original - mat
    # plt.plot(data_original[0, :])
    # # plt.figure()
    for i in list(range(clean.shape[0]))[:]:
        axs[2].plot(clean[i, :], color = line_colors[i])
    # plt.show()
axs[2].set_ylabel("Residual")
plt.tight_layout()
plt.show()
plt.savefig("cuts-n-jumps-n-poly.jpg")
    # print(clean)


