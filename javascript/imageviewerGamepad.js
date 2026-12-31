(function () {
    const gamepads = new Map();

    function stop(state) {
        clearInterval(state.poll);
        clearInterval(state.wait);
        state.poll = state.wait = null;
    }

    function disconnect(index) {
        const state = gamepads.get(index);
        if (!state) return;
        stop(state);
        gamepads.delete(index);
    }

    function readAxis(index) {
        const gamepad = navigator.getGamepads()[index];
        if (!gamepad) {
            disconnect(index);
            return;
        }
        return gamepad.axes[0];
    }

    function sync(state, index) {
        if (!opts.js_modal_lightbox_gamepad) return stop(state);
        if (state.poll !== null) return;

        const poll = setInterval(() => {
            if (state.poll !== poll || state.wait !== null) return;
            const x = readAxis(index);
            if (x <= -0.3) {
                modalPrevImage(state.event);
            } else if (x >= 0.3) {
                modalNextImage(state.event);
            } else {
                return;
            }
            // The gallery click can stop this poll before the repeat timer is armed.
            if (state.poll !== poll) return;

            const start = Date.now();
            const repeat = opts.js_modal_lightbox_gamepad_repeat;
            const wait = setInterval(() => {
                if (state.wait !== wait) return;
                if (Math.abs(readAxis(index)) < 0.3 || Date.now() - start > repeat) {
                    clearInterval(wait);
                    state.wait = null;
                }
            }, 20);
            state.wait = wait;
        }, 10);
        state.poll = poll;
    }

    window.addEventListener("gamepadconnected", (event) => {
        const index = event.gamepad.index;
        disconnect(index);
        const state = { event, poll: null, wait: null };
        gamepads.set(index, state);
        sync(state, index);
    });
    window.addEventListener("gamepaddisconnected", (event) => disconnect(event.gamepad.index));

    const syncAll = () => gamepads.forEach(sync);
    onOptionsAvailable(syncAll);
    onOptionsChanged(syncAll);
})();

/*
Primarily for vr controller type pointer devices.
I use the wheel event because there's currently no way to do it properly with web xr.
 */
let isScrolling = false;
window.addEventListener("wheel", (e) => {
    if (!opts.js_modal_lightbox_gamepad || isScrolling) return;
    isScrolling = true;

    if (e.deltaX <= -0.6) {
        modalPrevImage(e);
    } else if (e.deltaX >= 0.6) {
        modalNextImage(e);
    }

    setTimeout(() => {
        isScrolling = false;
    }, opts.js_modal_lightbox_gamepad_repeat);
});
