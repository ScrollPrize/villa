"""Analytic surface geometry, exact projection and CPU/CUDA parity."""
import json
import pickle
import tempfile
import unittest
from pathlib import Path
import numpy as np

from build_support import load_build
load_build()
from vc_reader import Affine, Source, Storage, Surface, SurfaceRegistration, VolumeRegistration, Companion
from vc_reader.sampling import open_sample
from vc_reader.cuda import is_available
from test_source_storage import array


def host(a):
    return a.numpy() if hasattr(a,'numpy') else a


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        z,y,x=np.indices((12,14,16),dtype=np.float32)
        self.image=z*100+y*10+x
        self.reference=self.source('image',self.image,('z','y','x'),role='image',
            registration=VolumeRegistration('s','v',affine=Affine.identity(),volume_spacing_um=(1,1,1)))
        y,x=np.indices((8,9),dtype=np.float32)
        self.xyz=np.stack((x+3,y+2,np.full_like(x,5)))
        coords=self.source('xyz',self.xyz,('c','y','x'),role='scalar')
        self.surface=Surface('surface',coords.storage,'s','v',axes=('c','y','x'),component_order=('x','y','z'),
            xyz_to_volume=Affine.identity(),pixel_to_uv=((1,0,0),(0,1,0)),spacing_um=(1,1,1))
        self.labels=(y*9+x).astype(np.uint64)+(1<<40)
        self.label=self.source('ink',self.labels,('y','x'),role='label',registration=SurfaceRegistration(self.surface,((1,0,0),(0,1,0))))

    def source(self,name,data,axes,**kwargs):
        path=self.root/(name+'.zarr');array(path,data,{'_ARRAY_DIMENSIONS':axes})
        return Source(name,Storage(str(path),'zarr'),**kwargs)

    def backends(self):
        return ('cpu','cuda') if is_available() else ('cpu',)

    def test_layers_and_categorical_exactness(self):
        for backend in ('cpu',):
            with self.subTest(backend=backend),open_sample(self.reference,{'ink':self.label},backend=backend) as reader:
                result=reader.render_surface(self.surface,(1,2),(3,4),offsets_um=(-1,0,2))
                expected=np.stack([self.image[z,3:6,5:9] for z in (4,5,7)])[None]
                np.testing.assert_allclose(host(result['image'].data),expected)
                bicubic=reader.render_surface(self.surface,(1,2),(3,4),offsets_um=(-1,0,2),interpolation='bicubic')
                np.testing.assert_allclose(host(bicubic['image'].data),expected)  # a flat sheet: bicubic patches agree
                np.testing.assert_array_equal(host(result['ink'].data),self.labels[None,1:4,2:6])
                self.assertTrue(host(result['image'].valid).all())
                with self.assertRaisesRegex(ValueError,'explicit'):
                    reader.read((0,0,0),(1,1,1))

    def test_render_step_samples_every_step_th_uv_pixel(self):
        for backend in ('cpu',):
            with self.subTest(backend=backend),open_sample(self.reference,{'ink':self.label},backend=backend) as reader:
                full=reader.render_surface(self.surface,(1,0),(7,9),offsets_um=(0,1))
                strided=reader.render_surface(self.surface,(1,0),(3,5),offsets_um=(0,1),step=(3,2))
                np.testing.assert_array_equal(host(strided['image'].data),host(full['image'].data)[:,:,::3,::2])
                np.testing.assert_array_equal(host(strided['ink'].data),host(full['ink'].data)[:,::3,::2])
                self.assertEqual(strided.metadata['surface']['uv_step'],(3,2))
                with self.assertRaisesRegex(ValueError,'step'):
                    reader.render_surface(self.surface,(1,0),(1,1),step=0)

    def test_bicubic_patch_matches_containing_patch(self):
        # A curved sheet: a patch's window must carry the vertices its Hermite derivatives need,
        # so its border cells render as the same pixels of a larger patch.
        y,x=np.indices((8,9),dtype=np.float32)
        xyz=np.stack((x+3,y+2,6+1.5*np.sin(x/1.7)*np.cos(y/2.3)))
        coords=self.source('curved',xyz,('c','y','x'),role='scalar')
        surface=self.surface.replace(id='curved',geometry=coords.storage)
        with open_sample(self.reference) as reader:
            whole=reader.render_surface(surface,(0,0),(8,9),offsets_um=(-2,0,2),interpolation='bicubic')
            part=reader.render_surface(surface,(2,3),(3,3),offsets_um=(-2,0,2),interpolation='bicubic')
            np.testing.assert_array_equal(host(part['image'].valid),host(whole['image'].valid)[:,:,2:5,3:6])
            np.testing.assert_allclose(host(part['image'].data),host(whole['image'].data)[:,:,2:5,3:6],rtol=0,atol=1e-3)

    def test_projection_crop_padding_thickness_and_tiling(self):
        results=[]
        for backend in self.backends():
            with self.subTest(backend=backend),open_sample(self.reference,{'ink':self.label},backend=backend) as reader:
                result=reader.project_surface(self.surface,(2,2),(2,3),label_target='ink',padding_um=1)
                meta=result.metadata['projection'];self.assertEqual(meta['origin_zyx'],(4,2,3));self.assertEqual(meta['shape_zyx'],(3,6,7))
                z,y,x=meta['origin_zyx'];d,h,w=meta['shape_zyx']
                np.testing.assert_array_equal(host(result['image'].data),self.image[None,z:z+d,y:y+h,x:x+w])
                coverage=host(result['ink'].valid);self.assertEqual(int(coverage.sum()),42)
                np.testing.assert_array_equal(host(result['ink'].data)[coverage],self.labels[:6,:7].ravel())
                # One label pixel per voxel on a flat unit sheet: nothing disagrees.
                self.assertFalse(host(result['ink'].masks['conflict']).any())
                tiled=np.zeros_like(host(result['ink'].data));tilevalid=np.zeros_like(coverage)
                for tile in reader.iter_project_surface(self.surface,(2,2),(2,3),label_target='ink',padding_um=1,tile_size=(1,2,3)):
                    at=tuple(a-b for a,b in zip(tile.metadata['projection']['origin_zyx'],meta['origin_zyx']))
                    sl=(slice(None),*(slice(a,a+n) for a,n in zip(at,tile['ink'].data.shape[1:])))
                    tiled[sl]=host(tile['ink'].data);tilevalid[sl]=host(tile['ink'].valid)
                np.testing.assert_array_equal(tiled,host(result['ink'].data));np.testing.assert_array_equal(tilevalid,coverage)
                band=reader.project_surface(self.surface,(2,2),(2,3),label_target='ink',thickness_um=2)
                self.assertEqual(band.metadata['projection']['shape_zyx'][0],3)
                self.assertGreater(host(band['ink'].valid).sum(),15)
                results.append((host(result['ink'].data),coverage))
        for result in results[1:]:
            for actual,expected in zip(result,results[0]):np.testing.assert_array_equal(actual,expected)


    def test_crop_context_contains_continuing_sheet_and_labels(self):
        labels=(np.indices((8,9))[1]>=4).astype(np.uint8)
        supervision=np.ones((8,9),np.uint8);supervision[0]=0
        mask=self.source('support',supervision,('y','x'),role='label')
        ink=self.source('binary',labels,('y','x'),role='label',registration=self.label.registration,
                        companions=(Companion('supervision',mask,same_grid=True),))
        outputs=[]
        for backend in self.backends():
            with self.subTest(backend=backend),open_sample(self.reference,{'ink':ink},backend=backend) as reader:
                result=reader.project_surface(self.surface,(3,3),(1,1),label_target='ink',padding_um=2)
                annotation=result['ink'];origin=result.metadata['projection']['origin_zyx']
                z,y,x=np.indices(annotation.data.shape[1:])
                z+=origin[0];y+=origin[1];x+=origin[2]
                expected=(z==5)&(x>=3)&(x<=11)&(y>=2)&(y<=9)
                np.testing.assert_array_equal(host(annotation.masks['coverage'])[0],expected)
                np.testing.assert_array_equal(host(annotation.valid)[0],expected)
                np.testing.assert_array_equal(host(annotation.data)[0][expected],(x[expected]>=7).astype(np.uint8))
                # The seed label is zero. Positive labels must also be read from
                # the continuing sheet in the padded part of this same crop.
                self.assertTrue(host(annotation.data).any())
                self.assertTrue(host(annotation.masks['coverage'])[0,:,:,0].any())
                self.assertTrue(host(annotation.masks['coverage'])[0,:,:,-1].any())
                self.assertEqual(result.metadata['projection']['annotation_extent'],'crop')
                outputs.append((host(annotation.data),host(annotation.masks['coverage']),host(annotation.valid),
                                host(annotation.masks['supervision']),host(annotation.masks['conflict'])))
        for result in outputs[1:]:
            for actual,expected in zip(result,outputs[0]):np.testing.assert_array_equal(actual,expected)

    def test_padding_preserves_existing_annotations_and_geometry_holes(self):
        xyz=self.xyz.copy();xyz[:,3,3]=np.nan
        surf=self.surface.replace(geometry=self.source('hole',xyz,('c','y','x'),role='scalar').storage)
        ink=self.source('hole-label',np.ones((8,9),np.uint8),('y','x'),role='label',
                        registration=SurfaceRegistration(surf,((1,0,0),(0,1,0))))
        for backend in self.backends():
            with self.subTest(backend=backend),open_sample(self.reference,{'ink':ink},backend=backend) as reader:
                small=reader.project_surface(surf,(2,2),(4,4),label_target='ink')
                large=reader.project_surface(surf,(2,2),(4,4),label_target='ink',padding_um=2)
                origin=small.metadata['projection']['origin_zyx']
                offset=tuple(a-b for a,b in zip(origin,large.metadata['projection']['origin_zyx']))
                region=(slice(None),*(slice(a,a+n) for a,n in zip(offset,small['ink'].data.shape[1:])))
                for key in ('coverage','conflict'):
                    np.testing.assert_array_equal(host(small['ink'].masks[key]),host(large['ink'].masks[key])[region])
                np.testing.assert_array_equal(host(small['ink'].valid),host(large['ink'].valid)[region])
                np.testing.assert_array_equal(host(small['ink'].data),host(large['ink'].data)[region])
                hole=(0,*(p-a for p,a in zip((5,5,6),origin)))
                self.assertFalse(host(small['ink'].masks['coverage'])[hole])
                self.assertFalse(host(small['ink'].valid)[hole])
                # Actual outer geometry boundaries remain boundaries.
                coverage=host(large['ink'].masks['coverage'])[0]
                z,y,x=np.indices(coverage.shape)
                oz,oy,ox=large.metadata['projection']['origin_zyx']
                outside=(x+ox<3)|(x+ox>11)|(y+oy<2)|(y+oy>9)
                self.assertFalse(coverage[outside].any())

    def test_geometric_hint_does_not_turn_missing_labels_into_negatives(self):
        ink=self.source('partial-label',np.ones((8,4),np.uint8),('y','x'),role='label',registration=self.label.registration)
        # This annotation has no pixels in this surface's UV range at all.
        absent=ink.replace(id='absent',registration=SurfaceRegistration(self.surface,((1,0,1000),(0,1,1000))))
        for backend in self.backends():
            with self.subTest(backend=backend),open_sample(self.reference,{'ink':ink,'absent':absent},backend=backend) as reader:
                result=reader.project_surface(self.surface,(3,2),(1,1),label_target='ink',padding_um=3)
                annotation=result['ink']
                coverage=host(annotation.masks['coverage']);valid=host(annotation.valid)
                unknown=coverage&~valid
                self.assertTrue(unknown.any())
                self.assertTrue((host(annotation.data)[valid]==1).all())
                self.assertFalse(valid[unknown].any())
                self.assertFalse(host(result['absent'].valid).any())
                np.testing.assert_array_equal(host(result['absent'].masks['coverage']),coverage)
                self.assertFalse(host(result['absent'].masks['conflict']).any())

    def test_projection_finds_sheet_returning_from_distant_uv_region(self):
        y,x=np.indices((8,130),dtype=np.float32)
        physical_x=np.where(x<=8,x+3,np.where(x>=121,132-x,100)).astype(np.float32)
        xyz=np.stack((physical_x,y+2,np.full_like(x,5)))
        surf=self.surface.replace(geometry=self.source('returning-sheet',xyz,('c','y','x'),role='scalar').storage)
        ink=self.source('returning-label',(x>=121).astype(np.uint8),('y','x'),role='label',
                        registration=SurfaceRegistration(surf,((1,0,0),(0,1,0))))
        for backend in self.backends():
            with self.subTest(backend=backend),open_sample(self.reference,{'ink':ink},backend=backend) as reader:
                result=reader.project_surface(surf,(2,2),(2,2),label_target='ink')
                self.assertTrue(host(result['ink'].data)[host(result['ink'].valid)].all())  # nonzero beats zero
                self.assertTrue(host(result['ink'].masks['conflict']).any())  # remote fold carries ink
                # In-memory binary projection and registered label projection both
                # retain ink when zero and nonzero surface samples share a voxel.
                from vc_reader.resident import project_mask
                positions = np.ascontiguousarray(xyz[::-1].transpose(1, 2, 0))
                normals = np.zeros_like(positions); normals[..., 0] = 1
                support = (x >= 121)
                inputs = (support, positions, normals, np.ones(support.shape, bool))
                if backend == 'cuda':
                    from vc_reader.cuda import asarray
                    inputs = tuple(asarray(a) for a in inputs)
                origin = result.metadata['projection']['origin_zyx']
                union = host(project_mask(*inputs, origin, result['ink'].data.shape[1:], half_thickness=0))
                np.testing.assert_array_equal(union > 0, host(result['ink'].data)[0] > 0)

    def test_binary_band_matches_registered_projection_with_fanning_normals(self):
        from vc_reader import ValueFrame
        from vc_reader.resident import project_mask
        xyz = np.array([[[1.2, 3.2], [1.2, 3.2]],
                        [[1.2, 1.2], [3.2, 3.2]],
                        [[2.5, 2.5], [2.5, 2.5]]], np.float32)
        normals = np.array([[[-.8, .8], [-.8, .8]],
                            [[-.8, -.8], [.8, .8]],
                            [[1., 1.], [1., 1.]]], np.float32)
        normal = self.source('fanning-normals', normals, ('c','y','x'), role='normal',
            registration=SurfaceRegistration(self.surface, ((1,0,0),(0,1,0))),
            value_frame=ValueFrame(sample_id='s', volume_id='v', level=0), component_order=('x','y','z'))
        surface = self.surface.replace(geometry=self.source('fanning-xyz', xyz, ('c','y','x'), role='scalar').storage,
                                       normals=normal)
        positions = np.ascontiguousarray(xyz[::-1].transpose(1,2,0))
        directions = np.ascontiguousarray(normals[::-1].transpose(1,2,0))
        for values in (np.ones((2,2), np.uint8), np.array([[0,1],[1,0]], np.uint8)):
            label = self.source('fanning-label', values, ('y','x'), role='label',
                registration=SurfaceRegistration(surface, ((1,0,0),(0,1,0))))
            for backend in self.backends():
                with self.subTest(backend=backend, values=values.tolist()), open_sample(self.reference, {'ink':label}, backend=backend) as reader:
                    projected = reader.project_surface(surface, (0,0), (2,2), label_target='ink', thickness_um=2)
                    inputs = (values.astype(bool), positions, directions, np.ones((2,2), bool))
                    if backend == 'cuda':
                        from vc_reader.cuda import asarray
                        inputs = tuple(asarray(a) for a in inputs)
                    binary = project_mask(*inputs, projected.metadata['projection']['origin_zyx'],
                                          projected['ink'].data.shape[1:], half_thickness=1)
                    np.testing.assert_array_equal(host(binary)>0, host(projected['ink'].data)[0]>0)

    def test_validation_budget_worker_and_zero_labels(self):
        zero=self.label.replace(storage=self.source('zero',np.zeros((8,9),np.uint8),('y','x')).storage)
        with open_sample(self.reference,{'ink':zero}) as reader:
            result=reader.project_surface(self.surface,(2,2),(2,3),label_target='ink')
            self.assertEqual(int(result['ink'].valid.sum()),20);self.assertFalse(result['ink'].data.any())
            restored=pickle.loads(pickle.dumps(reader))
            with restored:
                np.testing.assert_array_equal(restored.project_surface(self.surface,(2,2),(2,3),label_target='ink')['ink'].valid,result['ink'].valid)
            for option in ({'thickness_um':-1},{'padding_um':float('nan')}):
                with self.assertRaises(ValueError):reader.project_surface(self.surface,(2,2),(2,3),label_target='ink',**option)
        with open_sample(self.reference,{'ink':self.label},surface_output_bytes=1) as reader:
            with self.assertRaisesRegex(MemoryError,'iter_project_surface'):
                reader.project_surface(self.surface,(2,2),(2,3),label_target='ink')
        with self.assertRaisesRegex(ValueError,'pixel_to_uv'):
            open_sample(self.reference,{'ink':self.label.replace(registration=SurfaceRegistration(self.surface))})

    def test_tifxyz_xy_scale_holes_boundaries_and_normal_sign(self):
        import json,tifffile
        root=self.root/'surface';root.mkdir()
        for axis,values in zip('xyz',self.xyz):tifffile.imwrite(root/(axis+'.tif'),values)
        (root/'meta.json').write_text(json.dumps({'scale':[.5,.25]}))
        mask=np.ones((8,9),np.uint8);mask[3,3]=0;tifffile.imwrite(root/'mask.tif',mask)
        surf=self.surface.replace(geometry=Storage(str(root),'tifxyz'),axes=('y','x'),pixel_to_uv=None)
        for backend in ('cpu',):
            with open_sample(self.reference,backend=backend) as reader:
                result=reader.render_surface(surf,(4,2),(1,1),offsets_um=(1,))
                np.testing.assert_allclose(host(result['image'].data),self.image[None,6:7,3:4,4:5])
                hole=reader.render_surface(surf,(12,6),(1,1))
                self.assertFalse(host(hole['image'].valid).any())
                outside=reader.render_surface(surf,(29,17),(1,1))
                self.assertFalse(host(outside['image'].valid).any())
        reverse=self.surface.replace(pixel_to_uv=((-1,0,8),(0,1,0)))
        with open_sample(self.reference) as reader:
            result=reader.render_surface(reverse,(1,6),(1,1),offsets_um=(1,))
            np.testing.assert_allclose(result['image'].data,self.image[None,4:5,3:4,5:6])

    def test_anisotropic_offsets_cross_volume_and_masks(self):
        from vc_reader import QueryContext,Frame
        mask=self.source('supervision',np.zeros((8,9),np.uint8),('y','x'),role='label')
        label=self.label.replace(companions=(Companion('supervision',mask,same_grid=True),))
        surf=self.surface.replace(spacing_um=(1,2,4))
        label=label.replace(registration=SurfaceRegistration(surf,((1,0,0),(0,1,0))))
        for backend in self.backends():
            with open_sample(self.reference,{'ink':label},backend=backend) as reader:
                if backend=='cpu':
                    layers=reader.render_surface(surf,(1,1),(1,1),offsets_um=(4,))
                    np.testing.assert_allclose(layers['image'].data,self.image[None,6:7,3:4,4:5])
                result=reader.project_surface(surf,(2,2),(2,3),label_target='ink')
                self.assertTrue(host(result['ink'].valid).any())
                self.assertFalse(host(result['ink'].masks['supervision']).any())
        moved=self.label.replace(query=QueryContext(Frame('s','other'),'transform',Affine.from_rows(((1,0,0,1),(0,1,0,2),(0,0,1,1)))))
        ref=self.reference.replace(registration=self.reference.registration.replace(volume_id='other'))
        with open_sample(ref,{'ink':moved}) as reader:
            result=reader.project_surface(self.surface,(2,2),(2,3),label_target='ink')
            self.assertEqual(result.metadata['projection']['origin_zyx'],(6,5,5))

    def test_rotated_patch_and_folded_conflicts(self):
        rotated=self.label.replace(registration=SurfaceRegistration(self.surface,((.8,-.3,2),(.3,.8,1))))
        results=[]
        for backend in self.backends():
            with open_sample(self.reference,{'ink':rotated},backend=backend) as reader:
                result=reader.project_surface(self.surface,(1,1),(3,3),label_target='ink',thickness_um=.8,padding_um=1)
                shape=result['ink'].data.shape
                fields={key:host(value) for key,value in {'value':result['ink'].data,'coverage':result['ink'].valid,
                                                        'conflict':result['ink'].masks['conflict']}.items()}
                tiled={key:np.zeros_like(value) for key,value in fields.items()}
                for tile in reader.iter_project_surface(self.surface,(1,1),(3,3),label_target='ink',thickness_um=.8,padding_um=1,tile_size=(2,3,4)):
                    at=tuple(a-b for a,b in zip(tile.metadata['projection']['origin_zyx'],result.metadata['projection']['origin_zyx']))
                    sl=(slice(None),*(slice(a,a+n) for a,n in zip(at,tile['ink'].data.shape[1:])))
                    for key,array in {'value':tile['ink'].data,'coverage':tile['ink'].valid,'conflict':tile['ink'].masks['conflict']}.items():tiled[key][sl]=host(array)
                for key in fields:np.testing.assert_array_equal(tiled[key],fields[key])
                results.append(fields)
        for result in results[1:]:
            for key in result:np.testing.assert_array_equal(result[key],results[0][key])

    def test_invalid_geometry_and_unsupported_annotation(self):
        invalid=self.xyz.copy();invalid[:]=np.nan
        bad=self.surface.replace(geometry=self.source('invalid',invalid,('c','y','x'),role='scalar').storage)
        label=self.label.replace(registration=SurfaceRegistration(bad,((1,0,0),(0,1,0))))
        with open_sample(self.reference,{'ink':label}) as reader:
            with self.assertRaisesRegex(ValueError,'no valid nondegenerate'):
                reader.project_surface(bad,(1,1),(2,2),label_target='ink')
        other=self.label.replace(id='other',registration=SurfaceRegistration(self.surface,((1,0,1000),(0,1,1000))))
        with open_sample(self.reference,{'ink':self.label,'other':other}) as reader:
            result=reader.project_surface(self.surface,(1,1),(2,2),label_target='ink')
            self.assertFalse(result['other'].valid.any());self.assertTrue(result['ink'].valid.any())

    def test_folded_overlap_exact_values_and_large_dense_output(self):
        xyz=self.xyz.copy();xyz[0]=np.abs(xyz[0]-7)+3
        surf=self.surface.replace(geometry=self.source('fold',xyz,('c','y','x'),role='scalar').storage)
        label=self.label.replace(registration=SurfaceRegistration(surf,((1,0,0),(0,1,0))))
        outputs=[]
        for backend in self.backends():
            with open_sample(self.reference,{'ink':label},backend=backend) as reader:
                result=reader.project_surface(surf,(1,0),(3,9),label_target='ink')
                self.assertTrue(host(result['ink'].masks['conflict']).any())
                outputs.append(host(result['ink'].data))
        for output in outputs[1:]:np.testing.assert_array_equal(output,outputs[0])
        big=self.surface.replace(xyz_to_volume=Affine.from_rows(((12,0,0,0),(0,1,0,0),(0,0,1,0))))
        label=self.label.replace(registration=SurfaceRegistration(big,((1,0,0),(0,1,0))))
        outputs=[]
        for backend in self.backends():
            with open_sample(self.reference,{'ink':label},backend=backend) as reader:
                result=reader.project_surface(big,(2,1),(2,7),label_target='ink')
                self.assertGreater(result['ink'].data.shape[-1],64)
                self.assertFalse(host(result['image'].valid).any())
                outputs.append(host(result['ink'].data))
        for output in outputs[1:]:np.testing.assert_array_equal(output,outputs[0])

    def test_explicit_normal_and_geometry_mask_registration(self):
        from vc_reader import ValueFrame
        normals=np.zeros_like(self.xyz);normals[2]=-1
        normal=self.source('normal',normals,('c','y','x'),role='normal',
            registration=SurfaceRegistration(self.surface,((1,0,0),(0,1,0))),
            value_frame=ValueFrame(sample_id='s',volume_id='v',level=0),component_order=('x','y','z'))
        mask=np.ones((8,9),np.uint8);mask[3,3]=0
        mask=self.source('geometry-mask',mask,('y','x'),role='label',registration=SurfaceRegistration(self.surface,((1,0,0),(0,1,0))))
        surf=self.surface.replace(normals=normal,mask=mask)
        for backend in ('cpu',):
            with open_sample(self.reference,backend=backend) as reader:
                result=reader.render_surface(surf,(1,1),(1,1),offsets_um=(1,))
                np.testing.assert_allclose(host(result['image'].data),self.image[None,4:5,3:4,4:5])
                result=reader.render_surface(surf,(3,3),(1,1))
                self.assertFalse(host(result['image'].valid).any())

    def test_render_sheared_uv_and_rotated_volume_frame(self):
        # Patch pixel (j, i) is UV (2 + i, 1 + j), the grid's column 1 + j and row 2 + i;
        # the mirrored UV grid flips the sheet normal.
        transposed=self.surface.replace(pixel_to_uv=((0,1,0),(1,0,0)))
        # Vertex (x, y, z) sits at volume (z, y, x): the sheet normal +z moves along volume x.
        swapped=self.surface.replace(xyz_to_volume=Affine.from_rows(((0,0,1,0),(0,1,0,0),(1,0,0,0))))
        with open_sample(self.reference) as reader:
            result=reader.render_surface(transposed,(1,2),(3,4),offsets_um=(0,1))
            for k,z in enumerate((5,4)):
                np.testing.assert_allclose(result['image'].data[0,k],self.image[z,4:8,4:7].T)
            result=reader.render_surface(swapped,(1,2),(3,4),offsets_um=(0,1.5))
            np.testing.assert_allclose(result['image'].data[0,0],self.image[5:9,3:6,5].T)
            np.testing.assert_allclose(result['image'].data[0,1],self.image[5:9,3:6,5].T+1.5)
            self.assertTrue(result['image'].valid.all())

    def test_render_volume_target_limits(self):
        wide=self.source('wide-seg',np.zeros(self.image.shape,np.uint32),('z','y','x'),role='label',
                         registration=self.reference.registration)
        with open_sample(self.reference,{'seg':wide}) as reader:
            with self.assertRaisesRegex(TypeError,'16 bits'):
                reader.render_surface(self.surface,(1,1),(1,1))
        if is_available():
            with open_sample(self.reference,backend='cuda') as reader:
                with self.assertRaisesRegex(TypeError,'uint8'):
                    reader.render_surface(self.surface,(1,1),(1,1))

    def test_render_whole_channel_volumes(self):
        # Each channel of a ZYXC or CZYX array renders as the same ZYX volume would, at
        # any channel and spatial chunking; validity is one per pixel.
        reg=self.reference.registration
        # The CUDA reader requires a uint8 scalar reference.
        reference=self.source('image8',(self.image%256).astype(np.uint8),('z','y','x'),role='image',registration=reg)
        channels=np.stack([self.image+1000*c for c in range(3)])
        signed=np.stack([(self.image%100-50+c).astype(np.int8) for c in range(3)])
        targets,expected={},{}
        for axes in (('z','y','x','c'),('c','z','y','x')):
            for chunk in (3,2,1):
                name=''.join(axes)+str(chunk)
                data=channels if axes[0]=='c' else np.moveaxis(channels,0,-1)
                targets[name]=self.chunked(name,data,tuple(chunk if a=='c' else 5 for a in axes),axes,reg)
                expected[name]=channels
        targets['int8']=self.chunked('int8',np.moveaxis(signed,0,-1),(5,5,5,2),('z','y','x','c'),reg)
        expected['int8']=signed.astype(np.float32)
        for backend in self.backends():
            with self.subTest(backend=backend),open_sample(reference,targets,backend=backend) as reader:
                for interpolation in ('linear','bicubic'):
                    result=reader.render_surface(self.surface,(1,2),(3,4),offsets_um=(-1,0,2),interpolation=interpolation)
                    for name,data in expected.items():
                        want=np.stack([data[:,z,3:6,5:9] for z in (4,5,7)],axis=1)
                        np.testing.assert_allclose(host(result[name].data),want,err_msg=name)
                        valid=host(result[name].valid)
                        self.assertEqual(valid.shape,(1,3,3,4))
                        self.assertTrue(valid.all())

    def chunked(self,name,data,chunks,axes,registration):
        path=self.root/(name+'.zarr');path.mkdir()
        (path/'.zarray').write_text(json.dumps(dict(zarr_format=2,shape=data.shape,chunks=chunks,dtype=data.dtype.str,
            compressor=None,filters=None,fill_value=0,order='C')))
        (path/'.zattrs').write_text(json.dumps({'_ARRAY_DIMENSIONS':axes}))
        for index in np.ndindex(*(-(-n//c) for n,c in zip(data.shape,chunks))):
            block=np.zeros(chunks,data.dtype)
            part=data[tuple(slice(i*c,(i+1)*c) for i,c in zip(index,chunks))]
            block[tuple(slice(0,n) for n in part.shape)]=part
            (path/'.'.join(map(str,index))).write_bytes(block.tobytes())
        return Source(name,Storage(str(path),'zarr'),role='image',axes=axes,registration=registration)

    def test_render_cuda_matches_cpu_on_uint8_volumes(self):
        if not is_available():
            self.skipTest('CUDA unavailable')
        import json,tifffile
        z,y,x=np.indices(self.image.shape)
        image=((z*37+y*11+x*5)%251).astype(np.uint8)
        reference=self.source('image8',image,('z','y','x'),role='image',registration=self.reference.registration)
        seg=self.source('seg8',image%7,('z','y','x'),role='label',registration=self.reference.registration)
        root=self.root/'surface8';root.mkdir()
        for axis,values in zip('xyz',self.xyz):tifffile.imwrite(root/(axis+'.tif'),values)
        (root/'meta.json').write_text(json.dumps({'scale':[.5,.25]}))
        tifxyz=self.surface.replace(geometry=Storage(str(root),'tifxyz'),axes=('y','x'),pixel_to_uv=None)
        swapped=self.surface.replace(xyz_to_volume=Affine.from_rows(((0,0,1,0),(0,1,0,0),(1,0,0,0))),spacing_um=(1,2,1))
        cases=((self.surface,{'seg':seg,'ink':self.label},(1,2),(3,4),(-1,0,2)),
               (tifxyz,{'seg':seg},(3,1),(20,30),(0,1.5)),(swapped,{'seg':seg},(1,2),(5,6),(0,.75)))
        for surface,targets,start,size,offsets in cases:
            outputs=[]
            for backend in ('cpu','cuda'):
                with self.subTest(surface=surface.id,backend=backend),open_sample(reference,targets,backend=backend) as reader:
                    result=reader.render_surface(surface,start,size,offsets_um=offsets)
                    outputs.append({(name,key):host(getattr(result[name],key)) for name in targets.keys()|{'image'}
                                    for key in ('data','valid')})
            self.assertTrue(outputs[0][('image','valid')].any())
            self.assertEqual(outputs[1][('seg','data')].dtype,np.uint8)
            for key,expected in outputs[0].items():
                np.testing.assert_array_equal(outputs[1][key],expected,err_msg=str((surface.id,key)))

    def test_face_contact_and_physical_band_metric(self):
        xyz=self.xyz.copy();xyz[2]+=.5
        surf=self.surface.replace(geometry=self.source('face',xyz,('c','y','x'),role='scalar').storage)
        label=self.label.replace(registration=SurfaceRegistration(surf,((1,0,0),(0,1,0))))
        ref=self.reference.replace(registration=self.reference.registration.replace(volume_spacing_um=(1,1,4)))
        for backend in self.backends():
            with open_sample(ref,{'ink':label},backend=backend) as reader:
                zero=reader.project_surface(surf,(2,2),(2,3),label_target='ink')
                self.assertEqual(zero.metadata['projection']['origin_zyx'][0],5)
                self.assertEqual(zero['ink'].data.shape[1],2)
                thin=reader.project_surface(surf,(2,2),(2,3),label_target='ink',thickness_um=7.9)
                self.assertEqual(thin['ink'].data.shape[1],2)
                thick=reader.project_surface(surf,(2,2),(2,3),label_target='ink',thickness_um=8)
                self.assertEqual(thick['ink'].data.shape[1],4)

    def test_bounded_index_local_reads_and_retained_outputs(self):
        from unittest.mock import patch
        y,x=np.indices((70,160),dtype=np.float32)
        xyz=np.stack((x/20+3,y/20+2,np.full_like(x,5)))
        surf=self.surface.replace(geometry=self.source('wide-grid',xyz,('c','y','x'),role='scalar').storage)
        labels=self.source('wide-labels',np.ones((70,160),np.uint8),('y','x'),role='label',registration=SurfaceRegistration(surf,((1,0,0),(0,1,0))))
        with open_sample(self.reference,{'ink':labels},plan_cache_bytes=64<<10,sampling_cache_bytes=2<<20) as reader:
            small=reader.project_surface(surf,(3,3),(4,4),label_target='ink')
            # The first crop indexes the complete sheet in bounded blocks.
            self.assertLessEqual(reader.stats()['surface']['largest_geometry_tile'],257)
            reader.project_surface(surf,(20,80),(4,4),label_target='ink')
            self.assertLessEqual(reader.stats()['surface']['largest_geometry_tile'],257)
            result=reader.project_surface(surf,(0,0),(70,160),label_target='ink')
            saved=result['ink'].data.copy()
            before=reader.stats()['surface']['geometry_read_bytes']
            reader.project_surface(surf,(0,0),(70,160),label_target='ink')
            self.assertEqual(reader.stats()['surface']['geometry_read_bytes'],before)
            stats=reader.stats()
            self.assertLessEqual(stats['plan_cache_bytes'],64<<10)
            self.assertLessEqual(stats['tile_cache_bytes'],2<<20)
        np.testing.assert_array_equal(result['ink'].data,saved)

    def test_big_endian_multichannel_labels_and_overlay_serialization(self):
        data=np.stack((self.labels%251,self.labels%193)).astype('>u2')
        label=self.source('colors',data,('c','y','x'),role='label',registration=self.label.registration)
        encoded=Source.from_dict(label.to_dict())
        self.assertEqual(encoded.registration.surface,self.surface)
        outputs=[]
        for backend in self.backends():
            with open_sample(self.reference,{'ink':encoded},backend=backend) as reader:
                if backend=='cpu':
                    layers=reader.render_surface(self.surface,(2,2),(2,3))
                    np.testing.assert_array_equal(layers['ink'].data,data[:,2:4,2:5])
                result=reader.project_surface(self.surface,(2,2),(2,3),label_target='ink')
                if backend=='cpu':self.assertEqual(result['ink'].data.dtype,data.dtype)
                outputs.append(host(result['ink'].data))
        for output in outputs[1:]:np.testing.assert_array_equal(output,outputs[0])

    def test_large_frame_origins_preserve_fractional_geometry(self):
        huge=2**26
        translation=Affine.from_rows(((1,0,0,huge+.25),(0,1,0,huge+.25),(0,0,1,huge+.25)))
        reference=self.reference.replace(registration=self.reference.registration.replace(affine=Affine.from_rows(((1,0,0,huge),(0,1,0,huge),(0,0,1,huge)))))
        uv=((1,0,huge),(0,1,huge))
        surf=self.surface.replace(xyz_to_volume=translation,pixel_to_uv=uv)
        label=self.label.replace(registration=SurfaceRegistration(surf,uv))
        for backend in self.backends():
            with open_sample(reference,{'ink':label},backend=backend) as reader:
                if backend=='cpu':
                    layers=reader.render_surface(surf,(huge+2,huge+2),(2,3))
                    expected=self.image[5,4:6,5:8]+np.float32(27.75)
                    np.testing.assert_allclose(layers['image'].data[0,0],expected,atol=1e-4)
                    np.testing.assert_array_equal(layers['ink'].data,self.labels[None,2:4,2:5])
                projected=reader.project_surface(surf,(2,2),(2,3),label_target='ink')
                self.assertEqual(projected.metadata['projection']['origin_zyx'],(5,4,5))
                self.assertTrue(host(projected['ink'].valid).any())
