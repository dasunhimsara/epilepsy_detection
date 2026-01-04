import napari
from napari_nifti_viewer import NiftiViewerWidget

nii_path = r"C:\Users\User\Desktop\epilepsy_detection\datasets\ds004199\sub-00001\anat\sub-00001_acq-iso08_T1w.nii.gz"
viewer = napari.Viewer()

# Add the NIfTI viewer plugin widget
widget = NiftiViewerWidget(viewer)
viewer.window.add_dock_widget(widget, name="NIfTI Viewer")

# Load the file as a layer manually
import nibabel as nib
img = nib.load(nii_path).get_fdata()

viewer.add_image(img, name="FLAIR MRI")

napari.run()
