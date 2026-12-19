/*
  @license
	Rollup.js v4.69.1
	Mon, 30 Nov 2026 10:44:31 GMT - commit c728cb2481bc0ef4cc29f59c5a3df2ca01f8e5c1

	https://github.com/rollup/rollup

	Released under the MIT License.
*/
'use strict';

Object.defineProperty(exports, Symbol.toStringTag, { value: 'Module' });

const setEnvironment = require('./shared/setEnvironment.js');
require('node:crypto');
require('node:fs/promises');
require('node:module');
require('node:path');
require('node:process');
require('node:url');
require('./shared/rollup.js');
require('./shared/parseAst.js');
require('./native.js');
require('path');
require('node:perf_hooks');
require('./getLogFilter.js');

const loadConfigFile = async (fileName, commandOptions = {}, watchMode = false) => {
    setEnvironment.setEnvironment(commandOptions.environment);
    return setEnvironment.loadConfigFile(fileName, commandOptions, watchMode);
};

exports.loadConfigFile = loadConfigFile;
//# sourceMappingURL=loadConfigFile.js.map
