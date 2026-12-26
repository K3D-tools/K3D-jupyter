const THREE = require('three');
const { lineStrategy } = require('../helpers/LineObjects');

/**
 * Loader strategy to handle Line object
 * @method Line
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configurations params from JSON
 * @return {Object} 3D object ready to render
 */
module.exports = lineStrategy('line', THREE.Line, () => null);
