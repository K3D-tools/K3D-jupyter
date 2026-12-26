/* eslint-disable */

module.exports = function (THREE) {
    function MeshLine() {
        this.positions = [];
        this.previous = [];
        this.next = [];
        this.side = [];
        this.width = [];
        this.indices_array = [];
        this.uvs = [];
        this.counters = [];
        this.geometry = new THREE.BufferGeometry();
    }

    MeshLine.prototype.setGeometry = function (g, segments, widths, colors, uvs) {
        let j;
        let c;
        let l;

        if (g instanceof Float32Array || g instanceof Array) {
            this.positions = new Float32Array(g.length * 2);
            this.counters = new Float32Array(2 * g.length / 3);

            for (j = 0; j < g.length; j += 3) {
                c = j / g.length;

                this.positions[j * 2] = this.positions[j * 2 + 3] = g[j];
                this.positions[j * 2 + 1] = this.positions[j * 2 + 4] = g[j + 1];
                this.positions[j * 2 + 2] = this.positions[j * 2 + 5] = g[j + 2];

                this.counters[j * 2] = this.counters[j * 2 + 1] = c;
            }
        }

        l = this.positions.length / 6;

        this.width = new Float32Array(l * 2);
        this.colors = new Float32Array(l * 6);
        this.uvs = new Float32Array(l * 4);

        for (j = 0; j < l; j++) {
            if (widths) {
                this.width[j * 2] = this.width[j * 2 + 1] = widths[j];
            } else {
                this.width[j * 2] = this.width[j * 2 + 1] = 1.0;
            }

            if (colors) {
                this.colors[j * 6] = this.colors[j * 6 + 3] = colors[j * 3];
                this.colors[j * 6 + 1] = this.colors[j * 6 + 4] = colors[j * 3 + 1];
                this.colors[j * 6 + 2] = this.colors[j * 6 + 5] = colors[j * 3 + 2];
            } else {
                this.colors[j * 6] = this.colors[j * 6 + 1] = this.colors[j * 6 + 2] = this.colors[j * 6 + 3] = this.colors[j * 6 + 4] = this.colors[j * 6 + 5] = 1.0;
            }

            if (uvs) {
                this.uvs[j * 4] = this.uvs[j * 4 + 2] = uvs[j];
                this.uvs[j * 4 + 1] = 0;
                this.uvs[j * 4 + 3] = 1;
            } else {
                this.uvs[j * 4] = this.uvs[j * 4 + 2] = j / (l - 1);
                this.uvs[j * 4 + 1] = 0;
                this.uvs[j * 4 + 3] = 1;
            }
        }

        this.process(segments);
    };

    MeshLine.prototype.compareV3 = function (a, b) {
        const aa = a * 6;
        const ab = b * 6;

        return (this.positions[aa] === this.positions[ab]) && (this.positions[aa + 1] === this.positions[ab + 1]) && (this.positions[aa + 2] === this.positions[ab + 2]);
    };

    MeshLine.prototype.copyV3 = function (a) {
        const aa = a * 6;
        return [this.positions[aa], this.positions[aa + 1], this.positions[aa + 2]];
    };

    MeshLine.prototype.process = function (segments) {
        const l = this.positions.length / 6;
        let j;
        let n;
        let k;
        let v;
        let o;

        this.previous = new Float32Array(12 * l / 2);
        this.next = new Float32Array(12 * l / 2);
        this.side = new Float32Array(l * 2);
        this.indices_array = new Uint32Array((Math.max(l, 1) - 1) * 6);

        for (j = 0; j < l; j++) {
            this.side[j * 2] = 1;
            this.side[j * 2 + 1] = -1;
        }

        if (segments) {
            for (j = 0; j < l; j += 2) {
                o = j / 2 * 12;

                this.previous[o] = this.previous[o + 3] = this.previous[o + 6] = this.previous[o + 9] = this.positions[j * 6];
                this.previous[o + 1] = this.previous[o + 4] = this.previous[o + 7] = this.previous[o + 10] = this.positions[j * 6 + 1];
                this.previous[o + 2] = this.previous[o + 5] = this.previous[o + 8] = this.previous[o + 11] = this.positions[j * 6 + 2];
            }

            for (j = 0; j < l; j += 2) {
                k = j + 1;
                o = j / 2 * 12;

                this.next[o] = this.next[o + 3] = this.next[o + 6] = this.next[o + 9] = this.positions[k * 6];
                this.next[o + 1] = this.next[o + 4] = this.next[o + 7] = this.next[o + 10] = this.positions[k * 6 + 1];
                this.next[o + 2] = this.next[o + 5] = this.next[o + 8] = this.next[o + 11] = this.positions[k * 6 + 2];
            }

            for (j = 0; j < l - 1; j += 2) {
                n = j * 2;
                this.indices_array[j * 6] = n;
                this.indices_array[j * 6 + 1] = n + 1;
                this.indices_array[j * 6 + 2] = n + 2;
                this.indices_array[j * 6 + 3] = n + 2;
                this.indices_array[j * 6 + 4] = n + 1;
                this.indices_array[j * 6 + 5] = n + 3;
            }
        } else {
            if (this.compareV3(0, l - 1)) {
                v = this.copyV3(l - 2);
            } else {
                v = this.copyV3(0);
            }

            this.previous[0] = this.previous[3] = v[0];
            this.previous[1] = this.previous[4] = v[1];
            this.previous[2] = this.previous[5] = v[2];

            for (j = 0; j < l - 1; j++) {
                v = this.copyV3(j);

                this.previous[6 + j * 6] = this.previous[6 + j * 6 + 3] = v[0];
                this.previous[6 + j * 6 + 1] = this.previous[6 + j * 6 + 4] = v[1];
                this.previous[6 + j * 6 + 2] = this.previous[6 + j * 6 + 5] = v[2];
            }

            for (j = 1; j < l; j++) {
                v = this.copyV3(j);

                this.next[(j - 1) * 6] = this.next[(j - 1) * 6 + 3] = v[0];
                this.next[(j - 1) * 6 + 1] = this.next[(j - 1) * 6 + 4] = v[1];
                this.next[(j - 1) * 6 + 2] = this.next[(j - 1) * 6 + 5] = v[2];
            }

            if (this.compareV3(l - 1, 0)) {
                v = this.copyV3(1);
            } else {
                v = this.copyV3(l - 1);
            }

            this.next[(l - 1) * 6] = this.next[(l - 1) * 6 + 3] = v[0];
            this.next[(l - 1) * 6 + 1] = this.next[(l - 1) * 6 + 4] = v[1];
            this.next[(l - 1) * 6 + 2] = this.next[(l - 1) * 6 + 5] = v[2];

            for (j = 0; j < l - 1; j++) {
                n = j * 2;

                this.indices_array[j * 6] = n;
                this.indices_array[j * 6 + 1] = n + 1;
                this.indices_array[j * 6 + 2] = n + 2;
                this.indices_array[j * 6 + 3] = n + 2;
                this.indices_array[j * 6 + 4] = n + 1;
                this.indices_array[j * 6 + 5] = n + 3;
            }
        }

        // a NaN separator on either side ends the run: folding it onto the current point takes the
        // one-sided branch of the shader. Done here, WGSL may assume there is no NaN to test for.
        for (j = 0; j < this.positions.length; j += 3) {
            [this.previous, this.next].forEach((neighbour) => {
                if (Number.isNaN(neighbour[j]) || Number.isNaN(neighbour[j + 1]) || Number.isNaN(neighbour[j + 2])) {
                    neighbour[j] = this.positions[j];
                    neighbour[j + 1] = this.positions[j + 1];
                    neighbour[j + 2] = this.positions[j + 2];
                }
            });
        }

        if (!this.attributes) {
            this.attributes = {
                position: new THREE.BufferAttribute(this.positions, 3),
                previous: new THREE.BufferAttribute(this.previous, 3),
                next: new THREE.BufferAttribute(this.next, 3),
                side: new THREE.BufferAttribute(this.side, 1),
                width: new THREE.BufferAttribute(this.width, 1),
                uv: new THREE.BufferAttribute(this.uvs, 2),
                index: new THREE.BufferAttribute(this.indices_array, 1),
                counters: new THREE.BufferAttribute(this.counters, 1),
                colors: new THREE.BufferAttribute(this.colors, 3),
            };
        } else {
            this.attributes.position.copyArray(this.positions);
            this.attributes.position.needsUpdate = true;
            this.attributes.previous.copyArray(this.previous);
            this.attributes.previous.needsUpdate = true;
            this.attributes.next.copyArray(this.next);
            this.attributes.next.needsUpdate = true;
            this.attributes.side.copyArray(this.side);
            this.attributes.side.needsUpdate = true;
            this.attributes.width.copyArray(this.width);
            this.attributes.width.needsUpdate = true;
            this.attributes.uv.copyArray(this.uvs);
            this.attributes.uv.needsUpdate = true;
            this.attributes.index.copyArray(this.indices_array);
            this.attributes.index.needsUpdate = true;
            this.attributes.colors.copyArray(this.colors);
            this.attributes.colors.needsUpdate = true;
        }

        this.geometry.setAttribute('position', this.attributes.position);
        this.geometry.setAttribute('previous', this.attributes.previous);
        this.geometry.setAttribute('next', this.attributes.next);
        this.geometry.setAttribute('side', this.attributes.side);
        this.geometry.setAttribute('width', this.attributes.width);
        this.geometry.setAttribute('uv', this.attributes.uv);
        this.geometry.setAttribute('counters', this.attributes.counters);
        this.geometry.setAttribute('colors', this.attributes.colors);

        this.geometry.setIndex(this.attributes.index);
    };

    const {
        Fn, If, vec2, vec4, float, attribute, uniform, texture, uv, select, max, normalize, all,
        cameraProjectionMatrix, modelViewMatrix, positionGeometry, positionView,
    } = THREE.TSL;
    const { depthFromViewZ } = require('./nodes');
    const emptyMap = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);

    emptyMap.needsUpdate = true;

    // screen-space ribbons: the quad is extruded in clip space, perpendicular to the line as drawn
    function MeshLineMaterial(parameters) {
        function check(v, d) {
            if (v === undefined) {
                return d;
            }

            return v;
        }

        parameters = parameters || {};

        const lineWidth = uniform(check(parameters.lineWidth, 1));
        const useMap = uniform(check(parameters.useMap, 0));
        const color = uniform(check(parameters.color, new THREE.Color(0xffffff)));
        const opacity = uniform(check(parameters.opacity, 1));
        const resolution = uniform(check(parameters.resolution, new THREE.Vector2(1, 1)));
        const sizeAttenuation = uniform(check(parameters.sizeAttenuation, 1) ? 1 : 0);
        const mapNode = texture(check(parameters.map, null) || emptyMap, uv());

        const previous = attribute('previous', 'vec3');
        const next = attribute('next', 'vec3');
        const side = attribute('side', 'float');
        const width = attribute('width', 'float');
        const colors = attribute('colors', 'vec3');

        const material = new THREE.MeshBasicNodeMaterial();

        // one pass even when transparent and double-sided, as the ShaderMaterial of 3.2 drew it
        material.forceSinglePass = true;

        material.vertexNode = Fn(() => {
            const aspect = resolution.x.div(resolution.y);
            const pixelWidthRatio = float(1.0).div(resolution.x.mul(cameraProjectionMatrix.element(0).x));
            const m = cameraProjectionMatrix.mul(modelViewMatrix);
            const finalPosition = m.mul(vec4(positionGeometry, 1.0)).toVar();
            const prevPos = m.mul(vec4(previous, 1.0));
            const nextPos = m.mul(vec4(next, 1.0));
            const fix = (i) => i.xy.div(i.w).mul(vec2(aspect, 1.0));
            const currentP = fix(finalPosition).toVar();
            const prevP = fix(prevPos).toVar();
            const nextP = fix(nextPos).toVar();

            const pixelWidth = finalPosition.w.mul(pixelWidthRatio);
            // what a unit takes up in clip space, whatever the camera's angle
            const unit = cameraProjectionMatrix.element(1).y;
            const w = select(
                sizeAttenuation.equal(1.0),
                // a hair over a pixel, or a distant line breaks up
                max(pixelWidth.mul(unit).mul(3.6 / Math.sqrt(3.0)), lineWidth.mul(width).mul(unit)),
                pixelWidth.mul(lineWidth).mul(width).mul(unit),
            );

            const dir = vec2(0.0).toVar();

            If(all(nextP.equal(currentP)), () => {
                dir.assign(normalize(currentP.sub(prevP)));
            }).ElseIf(all(prevP.equal(currentP)), () => {
                dir.assign(normalize(nextP.sub(currentP)));
            }).Else(() => {
                const dir1 = normalize(currentP.sub(prevP));
                const dir2 = normalize(nextP.sub(currentP));

                dir.assign(normalize(dir1.add(dir2)));
            });

            const normal = vec2(dir.y.negate().div(aspect), dir.x).mul(w.mul(0.5));

            finalPosition.xy.addAssign(normal.mul(side));

            return finalPosition;
        })();

        const fragmentColor = Fn(() => {
            const c = vec4(color.mul(colors), opacity).toVar();

            If(useMap.equal(1.0), () => {
                c.mulAssign(mapNode);
            });

            return c;
        })();

        material.colorNode = vec4(fragmentColor.rgb, 1.0);
        // a ribbon on a mesh edge would z-fight the faces it outlines: a hair towards the camera,
        // plus depthBias in view units where the caller knows how far the edges it outlines
        // are from the faces around them (voxel outlines, half a voxel)
        const depthBias = uniform(check(parameters.depthBias, 0.0));

        material.depthNode = depthFromViewZ(positionView.z.mul(1.0 - 1e-5).add(depthBias));
        material.opacityNode = fragmentColor.a;

        // the contract the objects write to: material.uniforms.name.value
        material.uniforms = {
            depthBias,
            lineWidth,
            useMap,
            color,
            opacity,
            resolution,
            sizeAttenuation,
            map: {
                get value() {
                    return mapNode.value === emptyMap ? null : mapNode.value;
                },
                set value(v) {
                    mapNode.value = v || emptyMap;
                },
            },
        };

        parameters.transparent = opacity.value !== 1.0;
        material.depthWrite = opacity.value === 1.0;

        delete parameters.lineWidth;
        delete parameters.map;
        delete parameters.useMap;
        delete parameters.color;
        delete parameters.opacity;
        delete parameters.resolution;
        delete parameters.sizeAttenuation;
        delete parameters.near;
        delete parameters.far;
        delete parameters.visibility;

        material.isMeshLineMaterial = true;
        material.setValues(parameters);

        return material;
    }

    return {
        MeshLine,
        MeshLineMaterial,
    };
};
