// one count for every instance: an adopted listener keeps its id, which must be free here too
let listenersIndex = 0;

/**
 * Listeners of the plot: on/off, and handing them over to a detached window.
 * @memberof K3D.Core
 * @param {Object} self the K3D instance the methods are added to
 * @param {Object} context what the constructor shares with its parts
 */
module.exports = function eventsApi(self, context) {
    const { shared } = context;

    self.on = function (eventName, listener) {
        shared.listeners[eventName] = shared.listeners[eventName] || {};
        shared.listeners[eventName][listenersIndex] = listener;

        listenersIndex += 1;
        return listenersIndex - 1;
    };

    self.off = function (eventName, id) {
        shared.listeners[eventName] = shared.listeners[eventName] || {};
        delete shared.listeners[eventName][id];
    };

    /**
     * Current event subscriptions, so a replacement instance can take them over.
     * detachWindow builds a new Core and copies it onto the old object; its on/off/dispatch
     * close over a fresh listeners map, so the subscriptions have to be carried across.
     * @memberof K3D.Core
     * @returns {Object}
     */
    self.getListeners = function () {
        return { listeners: shared.listeners, internal: shared.internalListeners };
    };

    /**
     * Take over subscriptions captured from another instance via getListeners().
     * @memberof K3D.Core
     * @param {Object} state
     */
    self.adoptListeners = function (state) {
        if (!state || !state.listeners) {
            return;
        }

        Object.keys(state.listeners).forEach((eventName) => {
            shared.listeners[eventName] = shared.listeners[eventName] || {};

            Object.keys(state.listeners[eventName]).forEach((id) => {
                // what the previous instance registered for itself serves its own dead world
                if (!state.internal.has(id)) {
                    shared.listeners[eventName][id] = state.listeners[eventName][id];
                }
            });
        });
    };
};
