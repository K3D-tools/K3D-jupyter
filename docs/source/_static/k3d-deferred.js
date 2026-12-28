// A heavy plot is a picture until it is clicked: then its data is fetched and it takes the place.
document.addEventListener('click', function (event) {
    var holder = event.target.closest ? event.target.closest('.k3d_deferred') : null;

    if (!holder || holder.dataset.loading) {
        return;
    }

    var button = holder.querySelector('button');
    var label = button.textContent;

    holder.dataset.loading = '1';
    button.textContent = 'Loading...';

    fetch(holder.dataset.src).then(function (response) {
        if (!response.ok) {
            throw new Error('HTTP ' + response.status);
        }

        var total = Number(response.headers.get('Content-Length')) || 0;

        // no body to read in parts, or no length to measure them against
        if (!response.body || !total || response.headers.get('Content-Encoding')) {
            return response.text();
        }

        var reader = response.body.getReader();
        var parts = [];
        var received = 0;

        return (function read() {
            return reader.read().then(function (step) {
                if (step.done) {
                    return new Blob(parts).text();
                }

                parts.push(step.value);
                received += step.value.length;
                button.textContent = 'Loading... ' + Math.round(100 * received / total) + '%';

                return read();
            });
        }());
    }).then(function (text) {
        // a fragment made this way runs its scripts, innerHTML would not
        holder.replaceWith(document.createRange().createContextualFragment(text));
    }).catch(function (error) {
        delete holder.dataset.loading;
        button.textContent = label + ' - failed, click to retry';
        console.error('K3D: the plot could not be loaded:', error);
    });
});
