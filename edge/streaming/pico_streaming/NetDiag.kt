package streaming

import android.content.Context
import android.net.ConnectivityManager
import android.net.LinkProperties
import android.net.Network
import android.net.NetworkCapabilities

/**
 * Connection diagnostics: captures a snapshot of the **device network state** at the moment a connection
 * fails, succeeds or the send path stalls, to tell three root-cause hypotheses apart in one go:
 * - cross-subnet route withdrawn (ENETUNREACH): `defaultRoute=false` or no route to the cloud;
 * - Wi-Fi actually dropped: `active=null` / `v4=[]`;
 * - "no internet" downgrade: `validated=false`.
 *
 * ⚠ Reads system network state only and **contains no credentials** (the host is already logged as cloud=; it is not a secret).
 * ⚠ Requires the `ACCESS_NETWORK_STATE` permission. Every exception is swallowed; it must never affect the link.
 */
object NetDiag {

    @Volatile private var ctx: Context? = null

    /** The host injects the applicationContext once at init. */
    fun init(context: Context?) {
        if (context != null && ctx == null) ctx = context.applicationContext
    }

    /** One-line network state summary. [host] only labels the target; no connection is made. */
    fun snapshot(host: String): String {
        val c = ctx ?: return "net{ctx=null}"
        return try {
            val cm = c.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
                ?: return "net{cm=null}"
            val nets = runCatching { cm.allNetworks.size }.getOrDefault(-1)
            val active: Network? = cm.activeNetwork
                ?: return "net{active=null nets=$nets dst=$host}"
            val caps: NetworkCapabilities? = cm.getNetworkCapabilities(active)
            val lp: LinkProperties? = cm.getLinkProperties(active)
            val transport = when {
                caps == null -> "?"
                caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) -> "WIFI"
                caps.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) -> "CELL"
                caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET) -> "ETH"
                caps.hasTransport(NetworkCapabilities.TRANSPORT_VPN) -> "VPN"
                else -> "other"
            }
            val validated = caps?.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)
            val internet = caps?.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
            val v4 = lp?.linkAddresses
                ?.mapNotNull { it.address?.hostAddress?.takeIf { a -> a.contains('.') } }
                ?.joinToString(",") ?: ""
            var hasDefault = false
            val gws = StringBuilder()
            lp?.routes?.forEach { r ->
                if (r.isDefaultRoute) {
                    hasDefault = true
                    r.gateway?.hostAddress?.let {
                        if (gws.isNotEmpty()) gws.append('/')
                        gws.append(it)
                    }
                }
            }
            "net{active=$transport validated=$validated internet=$internet v4=[$v4] " +
                "defaultRoute=$hasDefault gw=[$gws] ifc=${lp?.interfaceName ?: "?"} nets=$nets dst=$host}"
        } catch (t: Throwable) {
            "net{err=${t.javaClass.simpleName}:${t.message}}"
        }
    }
}
