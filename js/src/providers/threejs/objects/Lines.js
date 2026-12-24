const THREE = require('three');
const { lineStrategy } = require('../helpers/LineObjects');
const { uniqueEdges } = require('../helpers/LineData');

/**
 * Loader strategy to handle Lines object
 * @method Line
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configurations params from JSON
 * @return {Object} 3D object ready to render
 */
module.exports = lineStrategy('lines', THREE.LineSegments, uniqueEdges);
