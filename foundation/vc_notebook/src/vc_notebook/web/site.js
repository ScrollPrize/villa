// Where the app runs: on the notebook server, or in an exported folder opened
// from disk. There static.js provides the data and routes follow the '#'.
export const saved = window.vcStatic || null;
export const at = url => saved ? '#' + url : url;
export const here = saved ? new URL(location.hash.slice(1) || saved.home(), 'http://saved') : location;
