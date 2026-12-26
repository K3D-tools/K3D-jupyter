// Fails the build when a dependency file that webpack.config.js patches by path is not part of it.
//
// A rule's `test` is a path: once the dependency renames or drops the file, the rule matches
// nothing and the bundle ships unpatched, with no error anywhere. Naming the files here turns
// that into a build failure.

function missing(patterns, resources) {
    return patterns.filter((pattern) => !resources.some((resource) => pattern.test(resource)));
}

class RequiredModulesPlugin {
    constructor(patterns) {
        this.patterns = patterns;
    }

    apply(compiler) {
        compiler.hooks.thisCompilation.tap('RequiredModulesPlugin', (compilation) => {
            compilation.hooks.finishModules.tap('RequiredModulesPlugin', (modules) => {
                const resources = Array.from(modules, (module) => module.resource).filter(Boolean);

                missing(this.patterns, resources).forEach((pattern) => {
                    compilation.errors.push(new Error(`RequiredModulesPlugin: no module matches ${pattern}. `
                        + 'A rule in webpack.config.js patches that file; the dependency moved it, so '
                        + 'check the patch is still needed and point the rule at the new path.'));
                });
            });
        });
    }
}

module.exports = RequiredModulesPlugin;
module.exports.missing = missing;
