// A parallel scene of plain THREE.Mesh + MeshStandardMaterial mirroring K3DObjects for
// the path tracer. K3DObjects is the source of truth and is never modified.
const THREE = require('three');
const { mergeGeometries, mergeVertices } = require('three/examples/jsm/utils/BufferGeometryUtils');
const streamLine = require('../../helpers/Streamline');
const Fn = require('../../helpers/Fn');
const buffer = require('../../../../core/lib/helpers/buffer');
const { createMediumOwner } = require('./medium');
const colorMapHelper = require('../../../../core/lib/helpers/colorMap');
const timeSeries = require('../../../../core/lib/timeSeries');

// Ceiling on real sphere geometry in one BVH: leaves the default mesh_detail intact for
// ~66k points at detail 2 and ~20k at detail 3, and only lowers detail beyond that.
const TRIANGLE_BUDGET = 12000000;

function hasData(field) {
    return field && field.data && field.data.length > 0;
}

function opacityFunctionOf(json) {
    return hasData(json.opacity_function) ? json.opacity_function.data : null;
}

// color_range is a plain 2-element array on the wire, unlike the ndarrays
function usesColorMap(json) {
    return hasData(json.attribute) && hasData(json.color_map)
        && json.color_range && json.color_range.length === 2;
}

// the same 1024x1 gradient canvas the GPU paths sample, so baked colors match exactly
function colorMapSampler(colorMap, opacityFunction) {
    const canvas = colorMapHelper.createCanvasGradient(colorMap, 1024, 1, opacityFunction);
    const pixels = canvas.getContext('2d').getImageData(0, 0, 1024, 1).data;

    return function sample(t) {
        const i = Math.max(0, Math.min(1023, Math.round(t * 1023))) * 4;

        return [pixels[i] / 255.0, pixels[i + 1] / 255.0, pixels[i + 2] / 255.0, pixels[i + 3] / 255.0];
    };
}

// LinearFilter-equivalent trilinear sample of a [z, y, x] scalar grid at normalized coords
function trilinearSampler(data, shape) {
    const depth = shape[0];
    const height = shape[1];
    const width = shape[2];

    function at(x, y, z) {
        return data[z * width * height + y * width + x];
    }

    return function sample(u, v, w) {
        const x = Math.min(Math.max(u * width - 0.5, 0), width - 1);
        const y = Math.min(Math.max(v * height - 0.5, 0), height - 1);
        const z = Math.min(Math.max(w * depth - 0.5, 0), depth - 1);
        const x0 = Math.floor(x);
        const y0 = Math.floor(y);
        const z0 = Math.floor(z);
        const x1 = Math.min(x0 + 1, width - 1);
        const y1 = Math.min(y0 + 1, height - 1);
        const z1 = Math.min(z0 + 1, depth - 1);
        const fx = x - x0;
        const fy = y - y0;
        const fz = z - z0;

        const c00 = at(x0, y0, z0) * (1 - fx) + at(x1, y0, z0) * fx;
        const c10 = at(x0, y1, z0) * (1 - fx) + at(x1, y1, z0) * fx;
        const c01 = at(x0, y0, z1) * (1 - fx) + at(x1, y0, z1) * fx;
        const c11 = at(x0, y1, z1) * (1 - fx) + at(x1, y1, z1) * fx;

        return (c00 * (1 - fy) + c10 * fy) * (1 - fz) + (c01 * (1 - fy) + c11 * fy) * fz;
    };
}

// the path tracer requires identical wrap/filter flags on every texture in the scene
// the wrap modes stay: the tracer's atlas applies them per texture, and a glTF that repeats
// its map (BoxTextured: u in 5..6) clamped to one edge texel otherwise
function normalizeTexture(texture) {
    const clone = texture.clone();

    clone.minFilter = THREE.LinearFilter;
    clone.magFilter = THREE.LinearFilter;
    clone.generateMipmaps = false;
    clone.needsUpdate = true;

    return clone;
}

// every image slot the tracer reads; aoMap is not among them - it traces the occlusion
const TRACED_MAPS = ['map', 'emissiveMap', 'normalMap', 'roughnessMap', 'metalnessMap', 'alphaMap'];

// clone() intentionally drops the depth-peel onBeforeCompile and its expando uniforms
function sanitizeMaterial(material, json) {
    let clean = null;

    if (material.isMeshStandardMaterial || material.isMeshPhysicalMaterial) {
        clean = material.clone();
    } else if (material.isMeshBasicMaterial) {
        clean = new THREE.MeshStandardMaterial({
            color: material.color.clone(),
            vertexColors: material.vertexColors,
            side: material.side,
            opacity: material.opacity,
            roughness: 1.0,
            metalness: 0.0,
        });

        if (material.map) {
            clean.map = material.map;
        }
    } else {
        return null;
    }

    // undo the depth-peel branch flags; under peeling a blended mesh is not flagged transparent
    clean.blending = THREE.NormalBlending;
    clean.transparent = material.transparent || clean.opacity < 1.0
        || Boolean(json && json.alpha_mode === 'blend');
    clean.depthWrite = !clean.transparent;

    TRACED_MAPS.forEach((slot) => {
        if (clean[slot]) {
            clean[slot] = normalizeTexture(clean[slot]);
        }
    });
    clean.aoMap = null;

    return clean;
}

function bakeWorldMatrix(node, source) {
    node.matrixAutoUpdate = false;
    node.matrix.copy(source.matrixWorld);
    node.matrixWorld.copy(source.matrixWorld);

    return node;
}

// a colormap injected next to image maps is lost with onBeforeCompile: baked into the colours
function bakeInjectedColorMap(geometry, json) {
    const values = geometry.getAttribute('k3dColorMapValue');
    const sample = colorMapSampler(json.color_map.data, opacityFunctionOf(json));
    const existing = geometry.getAttribute('color');
    const itemSize = existing ? existing.itemSize : 3;
    const colors = new Float32Array(values.count * itemSize);

    for (let i = 0; i < values.count; i++) {
        const rgba = sample(values.getX(i));

        for (let c = 0; c < itemSize; c++) {
            const base = existing ? existing.array[i * itemSize + c] : 1.0;

            colors[i * itemSize + c] = c < 3 ? base * rgba[c] : base;
        }
    }

    // the raster object keeps its geometry; this shares every buffer but the colours
    const baked = new THREE.BufferGeometry();

    baked.index = geometry.index;
    Object.keys(geometry.attributes).forEach((name) => {
        baked.setAttribute(name, geometry.attributes[name]);
    });
    baked.setAttribute('color', new THREE.BufferAttribute(colors, itemSize));

    return baked;
}

// every buffer shared but the index, which the BVH build sorts, and without a bounds tree
function tracerOwnGeometry(source) {
    const geometry = new THREE.BufferGeometry();

    if (source.index) {
        geometry.setIndex(new THREE.BufferAttribute(source.index.array.slice(), 1));
    }

    Object.keys(source.attributes).forEach((name) => {
        geometry.setAttribute(name, source.attributes[name]);
    });
    source.groups.forEach((group) => {
        geometry.addGroup(group.start, group.count, group.materialIndex);
    });
    geometry.setDrawRange(source.drawRange.start, source.drawRange.count);

    if (source.boundingBox) {
        geometry.boundingBox = source.boundingBox.clone();
    }

    if (source.boundingSphere) {
        geometry.boundingSphere = source.boundingSphere.clone();
    }

    return geometry;
}

// The wavefront tracer never finishes a sample over an empty TLAS: its rounds run and no pixel
// is ever counted. A scene of labels alone, or text, is traced against one triangle of zero area.
function emptySceneAnchor() {
    const geometry = new THREE.BufferGeometry();

    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(9), 3));
    geometry.setAttribute('normal', new THREE.BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), 3));
    // the attribute set every proxy carries (MERGE_ATTRIBUTES): the kernels are compiled
    // against the union over the scene, and the medium hooks read these fields
    geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(12).fill(1.0), 4));
    geometry.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(6), 2));

    return new THREE.Mesh(geometry, new THREE.MeshStandardMaterial());
}

function buildPassthrough(sourceObj, json) {
    const group = new THREE.Group();

    sourceObj.traverse((obj) => {
        if (!obj.isMesh || !obj.visible || !obj.material || obj.material.color === undefined) {
            return;
        }

        // outlines and wireframes are screen-space ribbons: not traced, as they never were
        if (obj.material.isMeshLineMaterial) {
            return;
        }

        const material = sanitizeMaterial(obj.material, json);

        if (material === null) {
            return;
        }

        let geometry = obj.geometry;

        if (obj.material.userData.k3dColorMap && geometry.getAttribute('k3dColorMapValue')) {
            geometry = bakeInjectedColorMap(geometry, json);
            material.vertexColors = true;
        }

        // the tracer builds its BVH in place (it reorders the index) and adds normals and
        // tangents: the raster object's geometry, and the picking BVH on it, must not see that
        geometry = tracerOwnGeometry(geometry);

        const clone = new THREE.Mesh(geometry, material);

        // glass lets light through: a shadow ray stopped at it would leave everything behind it -
        // fog included - in its full shadow, and the glass dark against a lamp behind it.
        // Upstream's hidden-from-shadow-rays path passes it and weighs the light the bsdf rays
        // refract to by the share the surface stops, so nothing is counted twice
        if (material.transmission > 0) {
            clone.visibleToShadowRays = false;
        }

        group.add(bakeWorldMatrix(clone, obj));
    });

    return group.children.length > 0 ? group : null;
}

// baked with the base colour multiplied in, as the raster shaders multiply it
function pointColors(json, count) {
    const tint = new THREE.Color(json.color !== undefined ? json.color : 0xffffff);

    if (usesColorMap(json)) {
        const sample = colorMapSampler(json.color_map.data, opacityFunctionOf(json));
        const attribute = json.attribute.data;
        const colors = new Float32Array(count * 3);

        for (let i = 0; i < count; i++) {
            const rgba = sample(Fn.scaleToColorRange(attribute[i], json.color_range[0], json.color_range[1]));

            colors[i * 3] = rgba[0] * tint.r;
            colors[i * 3 + 1] = rgba[1] * tint.g;
            colors[i * 3 + 2] = rgba[2] * tint.b;
        }

        return colors;
    }

    if (hasData(json.colors) && json.colors.data.length === count) {
        return Fn.tintedColors(json.colors.data, tint);
    }

    return null;
}

// the tracer handles no instances and no point primitives: N points become one merged mesh
function buildPoints(json) {
    const positions = json.positions.data;
    const count = Math.floor(positions.length / 3);

    if (count === 0) {
        return null;
    }

    const shader = (json.shader || '3d').toLowerCase() === '3dspecular'
        ? '3d' : (json.shader || '3d').toLowerCase();
    const pointSize = typeof json.point_size !== 'undefined' ? json.point_size : 1.0;
    const sizes = (hasData(json.point_sizes) && json.point_sizes.data.length === count)
        ? json.point_sizes.data : null;

    // mesh_detail applies to every shader here - even a 'dot' point is real geometry
    const requested = typeof json.mesh_detail !== 'undefined' ? json.mesh_detail : 2;
    let detail = Math.max(0, Math.min(12, requested));

    // PolyhedronGeometry is an unindexed triangle soup; welding drops ~6x the vertex data
    function icosphereTemplate(level) {
        return mergeVertices(new THREE.IcosahedronGeometry(1, level));
    }

    let template = icosphereTemplate(detail);

    while (detail > 0 && (count * template.index.count) / 3 > TRIANGLE_BUDGET) {
        detail--;
        template = icosphereTemplate(detail);
    }

    if (detail !== requested) {
        console.warn(`K3D.cinematic: ${count} points at mesh_detail ${requested} exceed the `
            + `${TRIANGLE_BUDGET} triangle budget - rendering them at mesh_detail ${detail}`);
    }

    const tPos = template.attributes.position.array;
    const tIndex = template.index.array;
    const vPerSphere = template.attributes.position.count;
    const iPerSphere = tIndex.length;

    const outPos = new Float32Array(count * vPerSphere * 3);
    const outNorm = new Float32Array(count * vPerSphere * 3);
    const outIndex = new Uint32Array(count * iPerSphere);
    const colors = pointColors(json, count);
    const outColor = colors !== null ? new Float32Array(count * vPerSphere * 3) : null;

    for (let i = 0; i < count; i++) {
        // per-point sizes are absolute world diameters for billboards but point_size
        // multipliers for shader='mesh'; 'dot' has no world size, so point_size stands in
        const radius = shader === 'mesh'
            ? 0.5 * pointSize * (sizes !== null ? sizes[i] : 1.0)
            : 0.5 * (sizes !== null ? sizes[i] : pointSize);
        const px = positions[i * 3];
        const py = positions[i * 3 + 1];
        const pz = positions[i * 3 + 2];
        const vOff = i * vPerSphere * 3;

        for (let j = 0; j < vPerSphere; j++) {
            const nx = tPos[j * 3];
            const ny = tPos[j * 3 + 1];
            const nz = tPos[j * 3 + 2];

            outPos[vOff + j * 3] = px + radius * nx;
            outPos[vOff + j * 3 + 1] = py + radius * ny;
            outPos[vOff + j * 3 + 2] = pz + radius * nz;
            // a unit icosphere's positions are its normals
            outNorm[vOff + j * 3] = nx;
            outNorm[vOff + j * 3 + 1] = ny;
            outNorm[vOff + j * 3 + 2] = nz;

            if (outColor !== null) {
                outColor[vOff + j * 3] = colors[i * 3];
                outColor[vOff + j * 3 + 1] = colors[i * 3 + 1];
                outColor[vOff + j * 3 + 2] = colors[i * 3 + 2];
            }
        }

        const iOff = i * iPerSphere;
        const base = i * vPerSphere;

        for (let j = 0; j < iPerSphere; j++) {
            outIndex[iOff + j] = base + tIndex[j];
        }
    }

    const geometry = new THREE.BufferGeometry();

    geometry.setAttribute('position', new THREE.BufferAttribute(outPos, 3));
    geometry.setAttribute('normal', new THREE.BufferAttribute(outNorm, 3));
    geometry.setIndex(new THREE.BufferAttribute(outIndex, 1));

    if (outColor !== null) {
        geometry.setAttribute('color', new THREE.BufferAttribute(outColor, 3));
    }

    const material = new THREE.MeshStandardMaterial({
        roughness: typeof json.roughness !== 'undefined' ? json.roughness : 0.4,
        metalness: typeof json.metalness !== 'undefined' ? json.metalness : 0.0,
        opacity: typeof json.opacity !== 'undefined' ? json.opacity : 1.0,
        vertexColors: outColor !== null,
    });

    if (outColor === null) {
        material.color = new THREE.Color(json.color !== undefined ? json.color : 0xff00);
    }

    material.transparent = material.opacity < 1.0;
    material.depthWrite = !material.transparent;

    return new THREE.Mesh(geometry, material);
}

function tubeMaterial(json, geometry) {
    const material = new THREE.MeshStandardMaterial({
        emissive: 0,
        roughness: typeof json.roughness !== 'undefined' ? json.roughness : 0.4,
        metalness: typeof json.metalness !== 'undefined' ? json.metalness : 0.0,
        opacity: typeof json.opacity !== 'undefined' ? json.opacity : 1.0,
        side: THREE.DoubleSide,
    });

    if (usesColorMap(json)) {
        // Streamline already wrote the uv attribute - this only sets the map
        Fn.handleColorMap(geometry, json.color_map.data, json.color_range, null, material);
        material.map = normalizeTexture(material.map);
    } else {
        material.setValues({ color: 0xffffff, vertexColors: true });
    }

    material.transparent = material.opacity < 1.0;
    material.depthWrite = !material.transparent;

    return material;
}

// one polyline with NaN row separators, which Streamline splits natively. 'thick' names a
// full width while Streamline takes a radius (hence width/2); for 'simple', width = radius.
function buildLine(json) {
    const vertices = json.vertices.data;
    const count = Math.floor(vertices.length / 3);

    if (count < 2) {
        return null;
    }

    const width = typeof json.width !== 'undefined' ? json.width : 0.01;
    const radius = (json.shader || 'simple') === 'thick' ? width / 2.0 : width;
    const radialSegments = json.radial_segments || 8;
    const colorMapped = usesColorMap(json);
    const verticesColors = (!colorMapped && hasData(json.colors)
        && json.colors.data.length === count)
        ? buffer.colorsToFloat32Array(json.colors.data) : null;

    const geometry = streamLine(
        vertices,
        colorMapped ? json.attribute.data : null,
        radius,
        radialSegments,
        new THREE.Color(json.color !== undefined ? json.color : 0xff00),
        verticesColors,
        colorMapped ? json.color_range : null,
    );

    return new THREE.Mesh(geometry, tubeMaterial(json, geometry));
}

// undirected, deduplicated edges from indices - the same contract LinesSimple/LinesMesh apply
function uniqueEdges(json) {
    const vertices = json.vertices.data;
    const indices = Fn.guardIndices(json.indices.data, vertices, 'lines');
    const jump = json.indices_type === 'segment' ? 2 : 3;
    const vertexCount = Math.floor(vertices.length / 3);
    const seen = new Set();
    const edges = [];

    function addEdge(a, b) {
        const key = Math.min(a, b) * vertexCount + Math.max(a, b);

        if (!seen.has(key)) {
            seen.add(key);
            edges.push(a, b);
        }
    }

    for (let i = 0; i + jump <= indices.length; i += jump) {
        if (jump === 2) {
            addEdge(indices[i], indices[i + 1]);
        } else {
            addEdge(indices[i], indices[i + 1]);
            addEdge(indices[i + 1], indices[i + 2]);
            addEdge(indices[i + 2], indices[i]);
        }
    }

    return edges;
}

function buildLines(json) {
    const vertices = json.vertices.data;
    const edges = uniqueEdges(json);

    if (edges.length === 0) {
        return null;
    }

    const width = typeof json.width !== 'undefined' ? json.width : 0.01;
    const radius = (json.shader || 'simple') === 'thick' ? width / 2.0 : width;
    const radialSegments = json.radial_segments || 8;
    const colorMapped = usesColorMap(json);
    const vertexCount = Math.floor(vertices.length / 3);
    const sourceColors = (!colorMapped && hasData(json.colors)
        && json.colors.data.length === vertexCount)
        ? buffer.colorsToFloat32Array(json.colors.data) : null;
    const color = new THREE.Color(json.color !== undefined ? json.color : 0xff00);
    const geometries = [];

    for (let e = 0; e < edges.length; e += 2) {
        const a = edges[e];
        const b = edges[e + 1];
        const points = [
            vertices[a * 3], vertices[a * 3 + 1], vertices[a * 3 + 2],
            vertices[b * 3], vertices[b * 3 + 1], vertices[b * 3 + 2],
        ];
        const attributes = colorMapped
            ? [json.attribute.data[a], json.attribute.data[b]] : null;
        const verticesColors = sourceColors !== null
            ? [
                sourceColors[a * 3], sourceColors[a * 3 + 1], sourceColors[a * 3 + 2],
                sourceColors[b * 3], sourceColors[b * 3 + 1], sourceColors[b * 3 + 2],
            ] : null;

        geometries.push(streamLine(
            points,
            attributes,
            radius,
            radialSegments,
            color,
            verticesColors,
            colorMapped ? json.color_range : null,
        ));
    }

    const geometry = mergeGeometries(geometries);

    return new THREE.Mesh(geometry, tubeMaterial(json, geometry));
}

// Shaft endpoints and colors are read back from the live MeshLine geometry, which avoids
// the two objects' differing grid/scalar/matrix conventions: every input vertex is
// duplicated twice, so segment k owns expanded vertices 4k..4k+3.
function buildVectors(json, sourceObj) {
    const group = new THREE.Group();
    const radius = (typeof json.line_width !== 'undefined' ? json.line_width : 0.01) / 2.0;

    sourceObj.children.forEach((child) => {
        if (!child.isMesh || !child.visible) {
            return;
        }

        if (child.material && child.material.type === 'MeshLineMaterial') {
            const pos = child.geometry.attributes.position;
            const col = child.geometry.attributes.colors;
            const segments = Math.floor(pos.count / 4);
            const geometries = [];

            for (let k = 0; k < segments; k++) {
                const o = 4 * k;
                const t = 4 * k + 2;
                const points = [
                    pos.getX(o), pos.getY(o), pos.getZ(o),
                    pos.getX(t), pos.getY(t), pos.getZ(t),
                ];
                const verticesColors = col
                    ? [
                        col.getX(o), col.getY(o), col.getZ(o),
                        col.getX(t), col.getY(t), col.getZ(t),
                    ] : null;

                geometries.push(streamLine(
                    points,
                    null,
                    radius,
                    8,
                    new THREE.Color(0xffffff),
                    verticesColors,
                    null,
                ));
            }

            if (geometries.length > 0) {
                const mesh = new THREE.Mesh(
                    mergeGeometries(geometries),
                    new THREE.MeshStandardMaterial({
                        roughness: 0.4, metalness: 0.0, vertexColors: col !== undefined,
                    }),
                );

                group.add(mesh);
            }

            return;
        }

        if (child.material && child.material.isMeshBasicMaterial
            && child.geometry.attributes.color) {
            group.add(new THREE.Mesh(child.geometry, new THREE.MeshStandardMaterial({
                roughness: 0.4, metalness: 0.0, vertexColors: true,
            })));
        }
    });

    return group.children.length > 0 ? bakeWorldMatrix(group, sourceObj) : null;
}

// texture_text sprites become camera-facing quads frozen at prepare() time
function buildTextureText(sourceObj, camera) {
    const group = new THREE.Group();

    sourceObj.traverse((obj) => {
        if (!obj.isSprite || !obj.visible || !obj.material || !obj.material.map) {
            return;
        }

        const material = new THREE.MeshStandardMaterial({
            map: normalizeTexture(obj.material.map),
            transparent: true,
            alphaTest: 0.5,
            side: THREE.DoubleSide,
            roughness: 1.0,
            metalness: 0.0,
        });
        const quad = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), material);
        const worldPosition = obj.getWorldPosition(new THREE.Vector3());

        quad.position.copy(worldPosition);
        quad.scale.copy(obj.scale);
        quad.lookAt(camera.position);
        quad.updateMatrix();
        quad.updateMatrixWorld(true);
        quad.matrixAutoUpdate = false;

        group.add(quad);
    });

    return group.children.length > 0 ? group : null;
}

// GPU-colormapped surfaces keep their colors in ShaderMaterial uniforms or onBeforeCompile
// expandos that Material.clone() drops, so the scalar field is baked into per-vertex colors
// instead - interpolated linearly across triangles, not per-pixel as on the GPU.
function bakeScalarFieldMesh(sourceMesh, json, field, toFieldCoords) {
    const geometry = sourceMesh.geometry.clone();
    const position = geometry.attributes.position;
    const sample = trilinearSampler(field.data, field.shape);
    const colorMap = colorMapSampler(json.color_map.data, opacityFunctionOf(json));
    const colors = new Float32Array(position.count * 3);

    for (let i = 0; i < position.count; i++) {
        const uvw = toFieldCoords(position.getX(i), position.getY(i), position.getZ(i), i);
        const rgba = colorMap(Fn.scaleToColorRange(
            sample(uvw[0], uvw[1], uvw[2]),
            json.color_range[0],
            json.color_range[1],
        ));

        colors[i * 3] = rgba[0];
        colors[i * 3 + 1] = rgba[1];
        colors[i * 3 + 2] = rgba[2];
    }

    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    // baked into the colours, and an attribute the merged scene does not know
    geometry.deleteAttribute('k3dFieldCoord');

    const material = new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: typeof json.roughness !== 'undefined' ? json.roughness : 0.4,
        metalness: typeof json.metalness !== 'undefined' ? json.metalness : 0.0,
        opacity: typeof json.opacity !== 'undefined' ? json.opacity : 1.0,
        side: sourceMesh.material.side,
        flatShading: geometry.attributes.normal === undefined,
    });

    material.transparent = material.opacity < 1.0;
    material.depthWrite = !material.transparent;

    return bakeWorldMatrix(new THREE.Mesh(geometry, material), sourceMesh);
}

// the scalar DataTexture and the colormap live in a ShaderMaterial the passthrough cannot
// lift, so both are baked into one RGBA map
function buildTextureData(json, sourceMesh) {
    const height = json.attribute.shape[0];
    const width = json.attribute.shape[1];
    const data = json.attribute.data;
    const sample = colorMapSampler(json.color_map.data, opacityFunctionOf(json));
    const rgba = new Uint8Array(width * height * 4);

    for (let i = 0; i < width * height; i++) {
        const c = sample(Fn.scaleToColorRange(data[i], json.color_range[0], json.color_range[1]));

        rgba[i * 4] = Math.round(c[0] * 255);
        rgba[i * 4 + 1] = Math.round(c[1] * 255);
        rgba[i * 4 + 2] = Math.round(c[2] * 255);
        rgba[i * 4 + 3] = Math.round(c[3] * 255);
    }

    const texture = new THREE.DataTexture(
        rgba,
        width,
        height,
        THREE.RGBAFormat,
        THREE.UnsignedByteType,
    );

    texture.wrapS = THREE.ClampToEdgeWrapping;
    texture.wrapT = THREE.ClampToEdgeWrapping;
    texture.minFilter = THREE.LinearFilter;
    texture.magFilter = THREE.LinearFilter;
    texture.generateMipmaps = false;
    texture.needsUpdate = true;

    const material = new THREE.MeshStandardMaterial({
        map: texture,
        side: THREE.DoubleSide,
        roughness: 1.0,
        metalness: 0.0,
        transparent: true,
    });

    return bakeWorldMatrix(new THREE.Mesh(sourceMesh.geometry, material), sourceMesh);
}

function buildVolume(sourceObj, json) {
    const u = sourceObj.material && sourceObj.material.uniforms;

    if (!u || !u.volumeTexture || !u.volumeTexture.value || !u.colormap || !u.colormap.value) {
        return null;
    }

    if (json.chunks && json.chunks.length > 0) {
        // the tracer reads one dense texture; the texture of a chunked volume is its brick atlas
        console.warn('K3D.cinematic: a chunked volume is not rendered in the cinematic renderer yet');

        return null;
    }

    // the owner of the medium events in the unit box Volume.js marches, under the same matrix
    const mesh = createMediumOwner(sourceObj.matrixWorld, 0xffffff);

    mesh.userData.k3dVolume = {
        texture: u.volumeTexture.value,
        transferFunction: u.colormap.value,
        low: u.low.value,
        high: u.high.value,
        alphaCoef: u.alpha_coef.value,
        matrixWorld: mesh.matrixWorld,
        roughness: u.roughness ? u.roughness.value : 0.25,
        lightScale: u.light_scale ? u.light_scale.value : 1.0,
        metalness: u.metalness ? u.metalness.value : 0.0,
        gradientStep: u.gradient_step ? u.gradient_step.value : 0.005,
        anisotropy: scatteringAnisotropy(json),
    };
    // the raster volume layer skips the object the tracer took over; not JSON-safe, never clone proxies
    mesh.userData.k3dVolumeSource = sourceObj;

    return mesh;
}

// Henyey-Greenstein asymmetry of the medium's scattering: 0 scatters evenly, toward 1 mostly
// onward, so a beam glows only seen against its light
function scatteringAnisotropy(json) {
    const g = json && json.scattering_anisotropy;

    return typeof g === 'number' && Number.isFinite(g) ? Math.min(Math.max(g, -0.95), 0.95) : 0.85;
}

function isMeshVolume(json) {
    return hasData(json.volume) && hasData(json.volume_bounds)
        && Array.isArray(json.color_range) && json.color_range.length === 2
        && hasData(json.color_map);
}

// The tracer merges the whole proxy scene into one geometry and requires every mesh to carry
// the same attribute set (StaticGeometryGenerator takes the set from the first geometry and
// rejects the rest), so a scene mixing a vertex-coloured tube with plain icospheres loses the
// colours. A synthesised colour is white and so cannot tint a material with vertexColors off,
// which the tracer honours; uv is zeroed where nothing samples it. Colour keeps its alpha.
const MERGE_ATTRIBUTES = { color: 4, uv: 2 };

function normalizeMergeAttributes(node) {
    if (node === null) {
        return null;
    }

    node.traverse((mesh) => {
        if (!mesh.isMesh || !mesh.geometry) {
            return;
        }

        // the tracer skips the back faces of a FrontSide mesh: an opaque one wound inward traps every
        // ray. A blended one keeps its side, which decides how many layers show through
        if (mesh.material && mesh.material.side === THREE.FrontSide && !mesh.material.transparent) {
            mesh.material.side = THREE.DoubleSide;
        }

        const source = mesh.geometry;
        const position = source.getAttribute('position');
        const missing = Object.keys(MERGE_ATTRIBUTES)
            .filter((name) => !source.getAttribute(name));
        // an existing attribute of the wrong width is as bad as a missing one: the merged buffer
        // takes its stride from whichever mesh the generator reaches first
        const narrow = Object.keys(MERGE_ATTRIBUTES).filter((name) => {
            const attribute = source.getAttribute(name);

            return attribute && attribute.itemSize !== MERGE_ATTRIBUTES[name];
        });

        if (!position || (missing.length === 0 && narrow.length === 0)) {
            return;
        }

        // passthrough proxies share their geometry with the rasterised object, which must not
        // be touched: this shares every existing buffer and owns only the added ones
        const geometry = new THREE.BufferGeometry();

        geometry.index = source.index;
        Object.keys(source.attributes).forEach((name) => {
            geometry.setAttribute(name, source.attributes[name]);
        });
        source.groups.forEach((group) => {
            geometry.addGroup(group.start, group.count, group.materialIndex);
        });
        geometry.setDrawRange(source.drawRange.start, source.drawRange.count);

        missing.forEach((name) => {
            const itemSize = MERGE_ATTRIBUTES[name];
            const array = new Float32Array(position.count * itemSize);

            if (name === 'color') {
                array.fill(1.0);
            }

            geometry.setAttribute(name, new THREE.BufferAttribute(array, itemSize));
        });

        narrow.forEach((name) => {
            const itemSize = MERGE_ATTRIBUTES[name];
            const attribute = source.getAttribute(name);
            const array = new Float32Array(attribute.count * itemSize);

            // an RGB colour widened to RGBA is opaque
            if (name === 'color') {
                array.fill(1.0);
            }

            for (let i = 0; i < attribute.count; i++) {
                for (let c = 0; c < attribute.itemSize && c < itemSize; c++) {
                    array[i * itemSize + c] = attribute.array[i * attribute.itemSize + c];
                }
            }

            geometry.setAttribute(name, new THREE.BufferAttribute(array, itemSize));
        });

        mesh.geometry = geometry;
    });

    return node;
}

// A light of the plot (objects/Light.js) as the tracer collects it: a copy at the source's world
// transform, its spot or directional target placed with it
function buildLight(sourceObj) {
    const source = sourceObj.light;

    if (!source || !sourceObj.visible || !source.visible) {
        return null;
    }

    const group = new THREE.Group();
    const light = source.clone();

    group.matrixAutoUpdate = false;
    group.matrix.copy(sourceObj.matrixWorld);
    group.add(light);

    if (source.target) {
        light.target = source.target.clone();
        group.add(light.target);
    }

    light.radius = source.radius;
    light.isCircular = source.isCircular;
    light.visibleToCameraRays = source.visibleToCameraRays;
    group.updateMatrixWorld(true);

    return group;
}

function buildProxyForObject(sourceObj, json, camera) {
    const type = json.type;

    if (type === 'Light') {
        return buildLight(sourceObj);
    }

    if (type === 'VolumeSlice') {
        // A slice has no surface material to trace and no depth segments to composite
        // against, so it would cover traced geometry standing in front of it.
        console.warn('K3D.cinematic: volume_slice objects are not rendered in the cinematic '
            + 'renderer - use simple or advanced for slice views');

        return null;
    }

    if (type === 'Label' || type === 'Text' || type === 'Text2d' || type === 'MIP') {
        // labels are camera-mutated per frame; MIPs composite as a raster layer
        return null;
    }

    if (type === 'Volume') {
        return buildVolume(sourceObj, json);
    }

    if (type === 'Points') {
        const mesh = buildPoints(json);

        return mesh !== null ? bakeWorldMatrix(mesh, sourceObj) : null;
    }

    if ((type === 'Line' || type === 'Lines') && json.shader !== 'mesh') {
        const mesh = type === 'Line' ? buildLine(json) : buildLines(json);

        return mesh !== null ? bakeWorldMatrix(mesh, sourceObj) : null;
    }

    if (type === 'Vectors' || type === 'VectorField') {
        return buildVectors(json, sourceObj);
    }

    if (type === 'TextureText') {
        return buildTextureText(sourceObj, camera);
    }

    if (type === 'Texture' && usesColorMap(json)) {
        return buildTextureData(json, sourceObj);
    }

    if (type === 'Mesh' && isMeshVolume(json)) {
        const bounds = json.volume_bounds.data;

        return bakeScalarFieldMesh(sourceObj, json, json.volume, (x, y, z) => [
            (x - bounds[0]) / ((bounds[1] - bounds[0]) || 1.0),
            (y - bounds[2]) / ((bounds[3] - bounds[2]) || 1.0),
            (z - bounds[4]) / ((bounds[5] - bounds[4]) || 1.0),
        ]);
    }

    if (type === 'MarchingCubes' && usesColorMap(json)) {
        const at = sourceObj.geometry.attributes.k3dFieldCoord;

        return bakeScalarFieldMesh(
            sourceObj,
            json,
            json.attribute,
            (x, y, z, i) => [at.getX(i), at.getY(i), at.getZ(i)],
        );
    }

    return buildPassthrough(sourceObj, json);
}

module.exports = function createSceneProxy(K3D) {
    // keyed by object id: ids survive reloads, instances do not (addOrUpdateObject swaps
    // them without OBJECT_REMOVED)
    const cache = new Map();
    let cameraFacing = false;

    K3D.on(K3D.events.OBJECT_REMOVED, (id) => {
        cache.delete(String(id));
    });
    // An edit is index.js's call, not ours: it knows which keys moved, so it decides between
    // forget(), invalidate() and keeping the entry for syncMaterials. Dropping it here as well
    // emptied the cache under the material fast path, which then had nothing left to sync.

    return {
        // whether the last populate built anything frozen facing the camera, which only holds
        // for the camera it was built with
        hasCameraFacing() {
            return cameraFacing;
        },

        // mirrors every visible K3DObjects child into `scene`; returns the proxied count
        populate(scene, camera, options) {
            const world = K3D.getWorld();
            const alive = new Set();
            let proxied = 0;

            cameraFacing = false;
            // the tracer material tracks through one medium
            let volumeClaimed = false;
            const volumesSupported = !options || options.volumes !== false;

            // no rasterising loop runs in cinematic, so matrixWorld is stale until forced
            world.K3DObjects.updateMatrixWorld(true);

            world.K3DObjects.children.forEach((sourceObj) => {
                if (!sourceObj.visible) {
                    return;
                }

                const id = String(sourceObj.K3DIdentifier);
                const stored = world.ObjectsListJson[sourceObj.K3DIdentifier];

                if (!stored) {
                    return;
                }

                // a time-series trait is stored as the whole keyframe dictionary, so the
                // frame in force must be resolved before any builder reads .data
                const json = timeSeries.interpolateTimeSeries(
                    stored,
                    K3D.parameters.time,
                    K3D.parameters.timeInterpolation,
                ).json;

                if (json.type === 'Volume') {
                    if (!volumesSupported) {
                        // stays on the raster layer; the backend has already said why
                        return;
                    }

                    if (volumeClaimed) {
                        console.warn('K3D.cinematic: only the first volume is path traced - '
                            + `volume ${id} stays on the raster layer`);

                        return;
                    }

                    // the medium does not read the mask, so a masked volume keeps the
                    // raster path rather than being traced as if it had none
                    if (sourceObj.material && sourceObj.material.uniforms
                        && sourceObj.material.uniforms.mask && sourceObj.material.uniforms.mask.value) {
                        console.warn('K3D.cinematic: the path tracer does not apply volume masks - '
                            + `volume ${id} stays on the raster layer`);

                        return;
                    }

                    // the medium takes its density from the red channel and its colour from a
                    // transfer function, so an RGB volume would be traced as a fog shaped by
                    // red and tinted by a ramp that carries no colour at all
                    if (sourceObj.material && sourceObj.material.userData.k3dRgbVolume) {
                        console.warn('K3D.cinematic: the path tracer has no medium for colour per '
                            + `voxel - volume ${id} stays on the raster layer`);

                        return;
                    }

                    volumeClaimed = true;
                }

                alive.add(id);

                let entry = cache.get(id);

                if (json.type === 'TextureText') {
                    cameraFacing = true;
                }

                // camera-frozen billboards cannot be reused between frames
                if (!entry || entry.source !== sourceObj || json.type === 'TextureText') {
                    entry = {
                        source: sourceObj,
                        proxy: normalizeMergeAttributes(
                            buildProxyForObject(sourceObj, json, camera),
                        ),
                    };
                    cache.set(id, entry);
                }

                if (entry.proxy !== null) {
                    scene.add(entry.proxy);
                    proxied++;
                }
            });

            // objects removed without an event (disable(), reload visible=false)
            Array.from(cache.keys()).forEach((id) => {
                if (!alive.has(id)) {
                    cache.delete(id);
                }
            });

            return proxied;
        },

        // material-only edits keep the BVH; colour is excluded because for points and tubes
        // it is baked into vertex colours and so needs a rebuild
        syncMaterials() {
            const world = K3D.getWorld();

            cache.forEach((entry, id) => {
                const json = world.ObjectsListJson[entry.source.K3DIdentifier]
                    || world.ObjectsListJson[id];

                if (!json || entry.proxy === null) {
                    return;
                }

                entry.proxy.traverse((node) => {
                    if (!node.material) {
                        return;
                    }

                    if (typeof json.roughness !== 'undefined'
                        && node.material.roughness !== undefined) {
                        node.material.roughness = json.roughness;
                    }

                    if (typeof json.metalness !== 'undefined'
                        && node.material.metalness !== undefined) {
                        node.material.metalness = json.metalness;
                    }

                    // the tracer's surface parameters come from the raster object's uniforms,
                    // like they do in buildVolume: the proxy's own boundary material is
                    // upstream's fog material, and json here is not time-series resolved
                    if (node.userData.k3dVolume && node.userData.k3dVolumeSource.material) {
                        const source = node.userData.k3dVolumeSource.material.uniforms;

                        node.userData.k3dVolume.roughness = source.roughness.value;
                        node.userData.k3dVolume.metalness = source.metalness.value;
                        node.userData.k3dVolume.lightScale = source.light_scale.value;
                        // the transfer function too, so a colour-range edit needs no rebuild
                        node.userData.k3dVolume.low = source.low.value;
                        node.userData.k3dVolume.high = source.high.value;
                        node.userData.k3dVolume.alphaCoef = source.alpha_coef.value;
                        node.userData.k3dVolume.anisotropy = scatteringAnisotropy(json);

                        if (source.gradient_step) {
                            node.userData.k3dVolume.gradientStep = source.gradient_step.value;
                        }
                    }

                    if (typeof json.opacity !== 'undefined') {
                        node.material.opacity = json.opacity;
                        // alpha also comes from an opacity function, the way sanitizeMaterial saw it
                        const hasOpacityFunction = Boolean(json.opacity_function
                            && json.opacity_function.data
                            && json.opacity_function.data.length > 0);

                        node.material.transparent = json.opacity < 1.0 || hasOpacityFunction
                            || json.alpha_mode === 'blend';
                        node.material.depthWrite = !node.material.transparent;

                        if (json.alpha_mode === 'mask') {
                            node.material.alphaTest = (typeof json.alpha_cutoff !== 'undefined'
                                ? json.alpha_cutoff : 0.5) * json.opacity;
                        }
                    }

                    node.material.needsUpdate = true;
                });
            });
        },

        // one object's entry, for an edit that names it
        forget(id) {
            cache.delete(String(id));
        },

        invalidate() {
            cache.clear();
        },
    };
};

module.exports.emptySceneAnchor = emptySceneAnchor;
