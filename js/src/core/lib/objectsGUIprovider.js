const planeHelper = require('./helpers/planeGUI');
const { volumeShape } = require('./helpers/chunkedField');

// every change made in the page goes this way: the json, the scene, then whoever listens
function changeParameter(K3D, json, key, value, timeSeriesReload) {
    const change = {};

    json[key] = value;
    change[key] = value;

    if (key !== 'name') {
        K3D.reload(json, change, timeSeriesReload);
    }

    K3D.dispatch(K3D.events.OBJECT_CHANGE, {
        id: json.id,
        key,
        value,
    });
}

// [z, y, x] of the volume a slice cuts, taken from a keyframe when the volume is a time series
function slicedShape(json) {
    if (json.volume && json.volume.timeSeries) {
        const key = Object.keys(json.volume).find((k) => !Number.isNaN(parseFloat(k)));

        return volumeShape({ ...json, volume: json.volume[key] });
    }

    return volumeShape(json);
}

function update(K3D, json, GUI, changes) {
    // with the menu off there is no folder tree to update, and building one against the
    // destroyed dat.GUI leaves gui_map pointing at widgets that no longer exist - the rebuild
    // then sees every id as already present and adds nothing
    if (!K3D.gui) {
        return;
    }

    let sliceViewerControllers;

    function moveToGroup(config) {
        let parent;

        if (config.group != null) {
            if (typeof (K3D.gui_groups[config.group]) === 'undefined') {
                K3D.gui_groups[config.group] = GUI.addFolder(`${config.group}`).close();
            }

            parent = K3D.gui_groups[config.group];
        } else {
            parent = GUI;
        }

        // cleanup previous plance
        K3D.gui_map[config.id].parent.children.splice(K3D.gui_map[config.id].parent.children.indexOf(
            K3D.gui_map[config.id],
        ), 1);
        K3D.gui_map[config.id].parent.folders.splice(K3D.gui_map[config.id].parent.folders.indexOf(
            K3D.gui_map[config.id],
        ), 1);

        K3D.gui_map[config.id].parent = parent;
        K3D.gui_map[config.id].parent.$children.append(K3D.gui_map[config.id].domElement);

        // add to new place
        if (parent.children.indexOf(K3D.gui_map[config.id]) === -1) {
            parent.children.push(K3D.gui_map[config.id]);
        }

        if (parent.folders.indexOf(K3D.gui_map[config.id]) === -1) {
            parent.folders.push(K3D.gui_map[config.id]);
        }

        // remove empty groups
        Object.keys(K3D.gui_groups).forEach((group) => {
            if (K3D.gui_groups[group].children.length === 0) {
                K3D.gui_groups[group].destroy();
                delete K3D.gui_groups[group];
            }
        });
    }

    function addController(folder, obj, param, options1, options2, options3) {
        const controller = folder.add(obj, param, options1, options2, options3);
        folder.controllersMap[param] = controller;

        return controller;
    }

    function addColorController(folder, obj, param) {
        const controller = folder.addColor(obj, param);
        folder.controllersMap[param] = controller;

        return controller;
    }

    // controls that exist only for some values of another parameter
    const dependent = {
        // thick and mesh read it; simple draws one-pixel lines
        width: () => (json.type === 'Line' || json.type === 'Lines')
            && (json.shader === 'mesh' || json.shader === 'thick'),
        // only LineMesh and LinesMesh read it - it is the tube's cross-section
        radial_segments: () => (json.type === 'Line' || json.type === 'Lines')
            && json.shader === 'mesh',
        // the threshold of the mask mode alone
        alpha_cutoff: () => json.type === 'Mesh' && json.alpha_mode === 'mask',
    };

    function findControllers(param) {
        const folder = K3D.gui_map[json.id];
        let main;
        let low;
        let high;

        if (param === 'color_range') {
            low = folder.controllersMap[`_${param}_low`];
            high = folder.controllersMap[`_${param}_high`];

            if (typeof (low) !== 'undefined') {
                return [low, high];
            }
        } else {
            main = folder.controllersMap[param];
            if (typeof (main) !== 'undefined') {
                return [main];
            }
        }

        return [];
    }

    function tryUpdate(param) {
        const controllers = findControllers(param);

        controllers.forEach((controller) => {
            controller.object = json;
            controller.updateDisplay();
        });

        return controllers.length > 0;
    }

    if (!GUI) {
        return;
    }

    if (typeof (K3D.gui_map) === 'undefined') {
        K3D.gui_map = {};
    }

    if (typeof (K3D.gui_groups) === 'undefined') {
        K3D.gui_groups = {};
    }

    if (typeof (K3D.gui_counts) === 'undefined') {
        K3D.gui_counts = {};
    }

    if (typeof (K3D.gui_map[json.id]) === 'undefined') {
        // a new folder shows the whole object, whatever change brought it here
        changes = null;
        K3D.gui_counts[json.type] = K3D.gui_counts[json.type] + 1 || 1;
        let parent;

        if (json.group === null) {
            parent = GUI;
        } else {
            if (typeof (K3D.gui_groups[json.group]) === 'undefined') {
                K3D.gui_groups[json.group] = GUI.addFolder(`${json.group}`).close();
            }
            parent = K3D.gui_groups[json.group];
        }

        K3D.gui_map[json.id] = parent.addFolder(`${json.type} #${K3D.gui_counts[json.type]}`).close();

        K3D.gui_map[json.id].controllersMap = {};

        const listenerId = K3D.on(K3D.events.OBJECT_REMOVED, (id) => {
            if (id.toString() !== json.id.toString()) { return; }

            const folder = K3D.gui_map[json.id];

            if (!folder) {
                // The GUI can be torn down while this listener is still registered
                // (setMenuVisibility(false) clears gui_map), so there is nothing to destroy.
                K3D.off(K3D.events.OBJECT_REMOVED, listenerId);
                return;
            }

            folder.destroy();

            if (json.group !== null && K3D.gui_groups[json.group]) {
                if (K3D.gui_groups[json.group].children.length === 0) {
                    K3D.gui_groups[json.group].destroy();
                    delete K3D.gui_groups[json.group];
                }
            }

            delete K3D.gui_map[json.id];

            K3D.off(K3D.events.OBJECT_REMOVED, listenerId);
        });

        K3D.gui_map[json.id].listenersId = listenerId;
    }

    const defaultParams = ['visible', 'outlines', 'wireframe', 'flat_shading', 'use_head', 'head_size', 'line_width',
        'scale', 'font_size', 'font_weight', 'size', 'point_size', 'level', 'samples', 'alpha_coef', 'gradient_step',
        'shadow_delay', 'on_top', 'max_length', 'label_box', 'is_html',
        // One entry per parameter - these are matched with indexOf().
        'roughness', 'metalness', 'light_scale', 'mask_opacity'];

    const availableParams = defaultParams.concat(['color', 'origin_color', 'origin_color', 'head_color',
        'outlines_color', 'text', 'shader', 'shadow_res', 'shadow', 'width', 'radial_segments',
        'mesh_detail', 'opacity', 'color_range', 'name', 'group', 'color_map', 'mode',
        'direction', 'slice_x', 'slice_y', 'slice_z', 'volumeSliceMask',
        'emissive', 'emissive_intensity', 'alpha_mode', 'alpha_cutoff', 'normal_scale',
        'occlusion_strength', 'transmission', 'ior']);

    // handle sliceViewer
    if (json.type === 'VolumeSlice') {
        if (K3D.parameters.sliceViewerObjectId === -1) { // auto
            K3D.setSliceViewer(json);
            json.sliceViewer = true;
        }

        sliceViewerControllers = findControllers('sliceViewer');

        if (sliceViewerControllers.length === 0) {
            json.sliceViewer = (K3D.parameters.sliceViewerObjectId === json.id);
            addController(K3D.gui_map[json.id], json, 'sliceViewer').onChange((value) => {
                json.sliceViewer = value;

                if (value) {
                    K3D.setSliceViewer(json);
                } else {
                    K3D.setSliceViewer(0);
                }
            });
        }

        json.sliceViewer = (K3D.parameters.sliceViewerObjectId === json.id);
    }

    const params = (changes && Object.keys(changes)) || Object.keys(json);

    // a shader or alpha_mode change does not carry the dependent controls: revisit them
    if (changes && (params.indexOf('shader') !== -1 || params.indexOf('alpha_mode') !== -1)) {
        Object.keys(dependent).forEach((name) => {
            if (params.indexOf(name) === -1) {
                params.push(name);
            }
        });
    }

    params.forEach(function (param) {
        let colorMapLegendControllers;
        let controller;

        if (availableParams.indexOf(param) === -1) {
            return;
        }

        if (param === 'name') {
            if (json.name === null) {
                json.name = `${json.type} #${K3D.gui_counts[json.type]}`;
                K3D.gui_map[json.id].title(json.name);

                changeParameter(K3D, json, 'name', json.name);
            } else {
                K3D.gui_map[json.id].title(json.name);
            }
        }

        if (param === 'group') {
            moveToGroup(json);
        }

        if (param === 'color_range' && json[param].length >= 2) {
            json[`_${param}_low`] = json[param][0];
            json[`_${param}_high`] = json[param][1];

            // handle colorLegend
            colorMapLegendControllers = findControllers('colorLegend');

            if (colorMapLegendControllers.length === 0) {
                json.colorLegend = (K3D.parameters.colorbarObjectId === json.id);
                addController(K3D.gui_map[json.id], json, 'colorLegend').onChange((value) => {
                    json.colorLegend = value;

                    if (value) {
                        K3D.setColorMapLegend(json);
                    } else {
                        K3D.setColorMapLegend(0);
                    }
                });
            }
        }

        json.colorLegend = (K3D.parameters.colorbarObjectId === json.id);

        if (param === 'color_map' || param === 'color_range') {
            if (json.colorLegend) {
                K3D.setColorMapLegend(json);
            }
        }

        // removed before tryUpdate, which would refresh a stale control in place
        if (Object.prototype.hasOwnProperty.call(dependent, param) && !dependent[param]()) {
            const existing = K3D.gui_map[json.id].controllersMap[param];

            if (typeof (existing) !== 'undefined') {
                existing.destroy();
                delete K3D.gui_map[json.id].controllersMap[param];
            }

            return;
        }

        if (tryUpdate(param)) {
            return;
        }

        if (defaultParams.indexOf(param) !== -1 && !json[param].timeSeries) {
            // physically bounded parameters get a real slider instead of a free field
            const ranges = {
                roughness: [0.0, 1.0, 0.01],
                metalness: [0.0, 1.0, 0.01],
                // the trait has no ceiling; 1 is neutral and a few times that is plenty
                light_scale: [0.0, 4.0, 0.05],
                mask_opacity: [0.0, 1.0, 0.01],
            };

            addController(K3D.gui_map[json.id], json, param, ...(ranges[param] || []))
                .onChange(changeParameter.bind(this, K3D, json, param));
        }

        // special dependencies
        if (param === 'color') {
            if (['Line', 'Points', 'VectorField', 'Vectors'].indexOf(json.type) === -1) {
                addColorController(K3D.gui_map[json.id], json, param).onChange(
                    changeParameter.bind(this, K3D, json, param),
                );
            } else if (['Points', 'VectorField', 'Vectors'].indexOf(json.type) !== -1) {
                if (typeof (json.colors) === 'undefined' || json.colors.length === 0) {
                    addColorController(K3D.gui_map[json.id], json, param).onChange(
                        changeParameter.bind(this, K3D, json, param),
                    );
                }
            } else if (json.type === 'Line') {
                if ((typeof (json.colors) === 'undefined' || json.colors.length === 0)
                    && (typeof (json.attribute) === 'undefined' || json.attribute.length === 0)
                    && (typeof (json.color_range) === 'undefined' || json.color_range.length === 0)
                    && (typeof (json.color_map) === 'undefined' || json.color_map.length === 0)) {
                    addColorController(K3D.gui_map[json.id], json, param).onChange(
                        changeParameter.bind(this, K3D, json, param),
                    );
                }
            }
        }

        if (json[param] !== null && json[param].timeSeries) {
            return;
        }

        switch (param) {
            case 'origin_color':
            case 'head_color':
                if (typeof (json.colors) === 'undefined') {
                    addColorController(K3D.gui_map[json.id], json, param).onChange(
                        changeParameter.bind(this, K3D, json, param),
                    );
                }
                break;
            case 'outlines_color':
                addColorController(K3D.gui_map[json.id], json, param).onChange(
                    changeParameter.bind(this, K3D, json, param),
                );
                break;
            case 'emissive':
                if (json.type === 'Mesh') {
                    addColorController(K3D.gui_map[json.id], json, param).onChange(
                        changeParameter.bind(this, K3D, json, param),
                    );
                }
                break;
            case 'emissive_intensity':
                if (json.type === 'Mesh') {
                    addController(K3D.gui_map[json.id], json, param, 0, 10, 0.05)
                        .name('emissiveIntensity')
                        .onChange(changeParameter.bind(this, K3D, json, param));
                }
                break;
            case 'alpha_mode':
                if (json.type === 'Mesh') {
                    addController(K3D.gui_map[json.id], json, param, ['opaque', 'blend', 'mask'])
                        .name('alphaMode')
                        .onChange(changeParameter.bind(this, K3D, json, param));
                }
                break;
            case 'alpha_cutoff':
                if (dependent.alpha_cutoff()) {
                    addController(K3D.gui_map[json.id], json, param, 0, 1, 0.01)
                        .name('alphaCutoff')
                        .onChange(changeParameter.bind(this, K3D, json, param));
                }
                break;
            case 'normal_scale':
                // only a mesh with a normal map reads it
                if (json.type === 'Mesh' && json.normal_map && json.normal_map.data
                    && json.normal_map.data.length > 0) {
                    addController(K3D.gui_map[json.id], json, param, -2, 2, 0.01)
                        .name('normalScale')
                        .onChange(changeParameter.bind(this, K3D, json, param));
                }
                break;
            case 'transmission':
            case 'ior':
                // a transmissive mesh has the physical material these belong to
                if (json.type === 'Mesh' && json.transmission > 0) {
                    const [low, high] = param === 'ior' ? [1, 2.5] : [0, 1];

                    addController(K3D.gui_map[json.id], json, param, low, high, 0.01)
                        .onChange(changeParameter.bind(this, K3D, json, param));
                }
                break;
            case 'occlusion_strength':
                if (json.type === 'Mesh' && json.occlusion_map && json.occlusion_map.data
                    && json.occlusion_map.data.length > 0) {
                    addController(K3D.gui_map[json.id], json, param, 0, 1, 0.01)
                        .name('occlusionStrength')
                        .onChange(changeParameter.bind(this, K3D, json, param));
                }
                break;
            case 'text':
                if (json.type !== 'STL' && !Array.isArray(json.text)) {
                    addController(K3D.gui_map[json.id], json, param).onChange(
                        changeParameter.bind(this, K3D, json, param),
                    );
                }
                break;
            case 'shader':
                if (json.type === 'Points') {
                    addController(
                        K3D.gui_map[json.id],
                        json,
                        param,
                        ['3d', 'flat', 'mesh', 'dot'],
                    ).onChange(
                        changeParameter.bind(this, K3D, json, param),
                    );
                }

                if (json.type === 'Lines' || json.type === 'Line') {
                    addController(
                        K3D.gui_map[json.id],
                        json,
                        param,
                        ['simple', 'thick', 'mesh'],
                    ).onChange(
                        changeParameter.bind(this, K3D, json, param),
                    );
                }
                break;
            case 'mode':
                if (json.type === 'Label') {
                    addController(
                        K3D.gui_map[json.id],
                        json,
                        param,
                        ['dynamic', 'local', 'side'],
                    ).onChange(changeParameter.bind(this, K3D, json, param));
                }
                break;
            case 'slice_x':
                if (json.type === 'VolumeSlice') {
                    const shape = slicedShape(json);

                    addController(K3D.gui_map[json.id], json, param, -1, shape[2] - 1, 1).onChange(
                        changeParameter.bind(this, K3D, json, param),
                    );
                }
                break;
            case 'slice_y':
                if (json.type === 'VolumeSlice') {
                    const shape = slicedShape(json);

                    addController(K3D.gui_map[json.id], json, param, -1, shape[1] - 1, 1).onChange(
                        changeParameter.bind(this, K3D, json, param),
                    );
                }
                break;
            case 'slice_z':
                if (json.type === 'VolumeSlice') {
                    const shape = slicedShape(json);

                    addController(K3D.gui_map[json.id], json, param, -1, shape[0] - 1, 1).onChange(
                        changeParameter.bind(this, K3D, json, param),
                    );
                }
                break;
            case 'shadow_res':
                if (json.type === 'Volume') {
                    addController(K3D.gui_map[json.id], json, param, [32, 64, 128, 256, 512]).onChange(
                        changeParameter.bind(this, K3D, json, param),
                    );
                }
                break;
            case 'shadow':
                if (json.type === 'Volume') {
                    addController(K3D.gui_map[json.id], json, param, ['off', 'on_demand', 'dynamic']).onChange(
                        changeParameter.bind(this, K3D, json, param),
                    );
                }
                break;
            case 'width':
                if (dependent.width()) {
                    addController(K3D.gui_map[json.id], json, param).onChange(
                        changeParameter.bind(this, K3D, json, param),
                    );
                }
                break;
            case 'radial_segments':
                if (dependent.radial_segments()) {
                    addController(K3D.gui_map[json.id], json, param, 0, 64, 1)
                        .name('radialSeg')
                        .onChange(changeParameter.bind(this, K3D, json, param));
                }
                break;
            case 'mesh_detail':
                if (json.shader === 'mesh') {
                    addController(K3D.gui_map[json.id], json, param, 0, 12, 1).name('meshDetail').onChange(
                        changeParameter.bind(this, K3D, json, param),
                    );
                }
                break;
            case 'opacity':
                if (!json[param].timeSeries) {
                    addController(K3D.gui_map[json.id], json, param, 0, 1.0).name('opacity').onChange(
                        changeParameter.bind(this, K3D, json, param),
                    );
                }
                break;
            case 'color_range':
                if (json[param].length === 2) {
                    controller = addController(K3D.gui_map[json.id], json, `_${param}_low`)
                        .name('vmin').onChange((value) => {
                            changeParameter(K3D, json, 'color_range', [value, json.color_range[1]]);
                        });

                    if (controller.initialValue < 20) {
                        controller._step = 0.1;
                    }

                    controller = addController(K3D.gui_map[json.id], json, `_${param}_high`)
                        .name('vmax').onChange((value) => {
                            changeParameter(K3D, json, 'color_range', [json.color_range[0], value]);
                        });

                    if (controller.initialValue < 20) {
                        controller._step = 0.1;
                    }
                }
                break;
            default:
                break;
        }
    });

    if (json.type === 'Mesh') {
        if (typeof (K3D.gui_map[json.id].controllersMap.volumeSliceMask) === 'undefined') {
            json.volumeSliceMask = K3D.parameters.sliceViewerMaskObjectIds.indexOf(json.id) !== -1;

            addController(K3D.gui_map[json.id], json, 'volumeSliceMask').name('Slice mask').onChange((value) => {
                let ids = K3D.parameters.sliceViewerMaskObjectIds.slice();

                json.volumeSliceMask = value;

                if (value) {
                    if (ids.indexOf(json.id) === -1) {
                        ids.push(json.id);
                    }
                } else {
                    ids = ids.filter((id) => id !== json.id);
                }

                K3D.setSliceViewerMaskObjects(ids);
            });
        }

        const { controllersMap } = K3D.gui_map[json.id];

        // a time series has no widgets, like every other parameter
        if (json.slice_planes && json.slice_planes.timeSeries) {
            if (controllersMap.slice_planes) {
                controllersMap.slice_planes.destroy();
                delete controllersMap.slice_planes;
            }
        } else {
            if (typeof (controllersMap.slice_planes) === 'undefined') {
                controllersMap.slice_planes = K3D.gui_map[json.id].addFolder('Slice planes');
            }

            planeHelper.init(
                K3D,
                controllersMap.slice_planes,
                planeHelper.planeList(json.slice_planes),
                'slicePlanes',
                changeParameter.bind(null, K3D, json, 'slice_planes'),
            );
        }
    }

    // the light map exists only while shadows are on, and so does the method behind this
    if (json.type === 'Volume' && json.shadow && json.shadow !== 'off') {
        if (findControllers('refreshLightMap').length === 0) {
            const obj = {
                refreshLightMap() {
                    const object = K3D.getObjectById(json.id);

                    // shadows switched off since, or the volume hidden: nothing to refresh
                    if (!object || typeof (object.refreshLightMap) !== 'function') {
                        return;
                    }

                    object.refreshLightMap();
                    K3D.render();
                },
            };

            addController(K3D.gui_map[json.id], obj, 'refreshLightMap').name('Refresh light map');
        }
    }
}

module.exports = {
    update,
    slicedShape,
    changeParameter,
};
